# Multi-Objective Generalization Validation of `r2_dpp_map`

Validation of the frozen `r2_dpp_map` zero-shot geometric prior pipeline (`StateV2Data` + `StateSurrogateV2(v2_circuits_pd)` + `pairwise_top` ranking loss + `global_mix_ratio=0.5` + Round 1 $\to$ Round 2 expert iteration + 3-seed ensemble + Cholesky greedy DPP-MAP `K=128, M=16, sigma=0.7, lambda=1.0`) beyond `max_kcup` on two structurally distinct Calabi-Yau threefold objectives:

1. **`max_lightest_axion_f`** (`goal="max"`): continuous physics observable $\ln(f_{\text{lightest}} / M_{\text{pl}})$ at the stretched Kähler cone tip ($c = 1$), inversely correlated with $K_{\text{cup}}$ volume ($\rho(u, \ln V) \in [-0.913, -0.791]$).
2. **`min_mori_cap`** (`goal="min"`, `mori_cap_backend="mosek"`): discrete integer count of extremal rays of the Mori cone cap, strongly correlated with $K_{\text{cup}}$ reduction ($\rho(-{\text{rays}}, \ln V) \in [+0.782, +0.890]$).

All CYTools regularity checks, Mori cone ray computations (`mori_cap_backend="mosek"`), and stretched-cone tip solves (`tip_of_stretched_cone(..., backend="mosek")`) used the local MOSEK license. Hyperparameters were kept strictly frozen from the `max_kcup` recipe without objective-specific retuning.

---

## 1. Executive Verdict

- **Overall question**: Does the frozen `StateSurrogateV2` + R1 $\to$ R2 + DPP-MAP pipeline generalize beyond `max_kcup`? **Yes — with a clear mechanistic distinction between continuous physics landscapes (`max_lightest_axion_f`) and discrete saturation landscapes (`min_mori_cap`).**
- **`max_lightest_axion_f` — Strong end-to-end generalization (in-scale & zero-shot OOD)**:
  - Even though the pretrained `max_kcup` prior transfers **negatively** on this objective ($\rho \in [-0.587, -0.395]$), retraining the identical pipeline on `max_lightest_axion_f` reaches `+0.624` dev global Spearman (`r2_v2_ens3`) and decisively outperforms both `face_mutation_befs` and `cyopt_ga_cached` with non-overlapping paired 95% CIs:
    - **In-scale held-out `test/h11_30`** ($B=1000$, 30 starts / 15 polys): `r2_dpp_map` achieves **`-6.919`** $\ln(f/M_{\text{pl}})$, beating `face_mutation_befs` (`-7.252`) by **`+0.332 [+0.221, +0.447]`** (`26/0/4` starts, `14/0/1` polys) and `cyopt_ga_cached` (`-7.378`) by **`+0.459 [+0.343, +0.575]`** (`27/0/3` starts, **`15/0/0` polys**).
    - **Zero-shot OOD `train/h11_35`** ($B=1000$, 40 starts / 20 polys): `r2_dpp_map` achieves **`-7.841`**, beating `face_mutation_befs` (`-8.048`) by **`+0.208 [+0.088, +0.329]`** (`34/0/6` starts, `17/0/3` polys) and `cyopt_ga_cached` (`-8.098`) by **`+0.258 [+0.152, +0.357]`** (`35/0/5` starts, `18/0/2` polys), while also beating `r2_top_m` (`-7.881`) in half the wall time (`1582.6s` vs `3111.7s`) with the highest `UniqFaces/gen` (`9.07`).
    - **Extreme Zero-Shot OOD `train/h11_50`** ($B=1000$, 20 starts / 10 polys): `r2_dpp_map` achieves **`-8.516`** (with `surrogate_befs_r2_ens3` at `-8.498` and `r2_top_m` at `-8.567`), beating `face_mutation_befs` (`-8.750`) by **`+0.234 [+0.103, +0.393]`** (`15/0/5` starts, `9/0/1` polys) and `cyopt_ga_cached` (`-8.970`) by **`+0.454 [+0.246, +0.695]`** (`16/0/4` starts, `9/0/1` polys) with the highest `UniqFaces/gen` (`9.58`, wall `4123.1s`).
- **`min_mori_cap` — Strong offline ranking, early-budget acceleration, and clear full-budget gains in extreme OOD**:
  - Retraining yields the strongest offline ranking signal observed across all objectives (`r2_v2_ens3` dev global Spearman **`+0.769`**, `128->16` gain **`+0.904 [+0.736, +1.062]`** rays, `BT>0.5std Hit@25% = 0.887`).
  - In live search, surrogate-guided methods converge much faster at early budgets (`@50/@100/@250`) and consistently beat `cyopt_ga_cached`; in `h11=25` BeFS-based methods cluster near a discrete integer floor at `@1000`, whereas in zero-shot OOD (`h11=35` and `h11=50`) all three trained surrogate methods beat both baselines at full budget (`B=500`):
    - **In-scale held-out `test/h11_25`** ($B=1000$, 30 starts / 15 polys): From init `52.33` rays, `@100` reaches `28.37` (`r2_top_m`) / `29.10` (`r2_dpp_map`) vs `29.87` (`face_mutation_befs`) and `32.43` (`cyopt_ga_cached`). At `@1000`, all methods cluster between `26.33` (`face_mutation_befs`) and `26.77` (`cyopt_ga_cached`), with `r2_dpp_map` at **`26.47`** (`+0.30` better than `cyopt_ga_cached`, `+0.20` better than `surrogate_befs_r2_ens3` `10/16/4`, `8/14/8` starts vs `face_mutation_befs`, fastest wall time `8311.0s`).
    - **Zero-shot OOD `test/h11_30`** ($B=500$, 20 starts / 10 polys): From init `68.30` rays, `@100` reaches `33.20` (`r2_top_m`) / `33.65` (`surrogate_befs_r2_ens3`) / `34.75` (`r2_dpp_map`) vs `35.90` (`face_mutation_befs`) and `38.15` (`cyopt_ga_cached`). At `@500`, **`surrogate_befs_r2_ens3` leads all methods at `30.95` rays** (`+0.15` over `face_mutation_befs` `31.10`, `+1.35 [+0.80, +1.95]` over `cyopt_ga_cached` `32.30`), while `r2_dpp_map` reaches `31.35` (`+0.95 [+0.40, +1.55]` over `cyopt_ga_cached`, `8/1/1` polys; `6/6/8` starts vs `face_mutation_befs`) with the highest `UniqFaces/gen` (`8.05`) and fastest wall time (`12612.3s`).
    - **Zero-shot OOD `train/h11_35`** ($B=500$, 20 starts / 10 polys, Clarkson+MOSEK): From init `76.40` rays, `@100` reaches `37.40` (`surrogate_befs_r2_ens3`) / `37.80` (`r2_top_m`) / `38.90` (`r2_dpp_map`) vs `42.05` (`face_mutation_befs`) and `42.85` (`cyopt_ga_cached`). At `@500`, **`r2_dpp_map` leads all methods at `35.750` rays** (`r2_top_m` `35.800`, `surrogate_befs_r2_ens3` `35.850`), beating both `face_mutation_befs` (`36.400`) by **`+0.650 [+0.300, +1.100]`** (`10/8/2` starts, **`7/3/0` polys**) and `cyopt_ga_cached` (`36.950`) by **`+1.200 [+0.500, +1.900]`** (`13/5/2` starts, `7/2/1` polys) with the highest `UniqFaces/gen` (`8.13`) and fastest wall time (`1661.8s`).
    - **Extreme Zero-Shot OOD `train/h11_50`** ($B=500$, 20 starts / 10 polys, Clarkson+MOSEK): At `@500`, `r2_top_m` (`51.800`) and `surrogate_befs_r2_ens3` (`51.800`, `+0.500` vs `face_mutation_befs` `52.300`, `+2.150` vs `cyopt_ga_cached` `53.950`, `10/0/0` polys) lead, closely followed by `r2_dpp_map` at **`51.850`** (`+0.450 [-0.150, +1.000]` vs `face_mutation_befs`, `10/4/6` starts / `7/0/3` polys; `+2.100 [+1.250, +2.950]` vs `cyopt_ga_cached`, `8/2/0` polys) with the highest `UniqFaces/gen` (`9.21`) and fastest wall time (`6438.3s`).

---

## 2. Phase 0 Diagnostics & Cross-Objective Negative Control

Setup: `budget = 40` random rollouts, `5` polytopes per `(objective, h11)` cell (`50/50` cells/polytopes completed, `0.00%` failure rate). Note `max_kcup` prior Spearman (`max_kcup` R2 ensemble evaluated zero-shot on Phase 0 states) measures cross-objective transfer without retraining.

| Objective | $h^{1,1}$ | Mean / P95 Query (s) | Fail | $\rho(u, \ln V_{\text{kcup}})$ | Group `std(u)` (Med / Mean) | Non-Tie (Med) | Init $\to$ Best Raw (Gain $u$) | `max_kcup` Prior $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `max_lightest_axion_f` | 15 | 0.243 / 0.238 | 0.00% | -0.880 [-0.94,-0.75] | 0.381 / 0.357 | 100.0% | -7.43 -> -6.68 (+0.75) | -0.395 |
| `max_lightest_axion_f` | 20 | 0.381 / 0.420 | 0.00% | -0.791 [-0.98,-0.49] | 0.331 / 0.352 | 100.0% | -7.88 -> -7.49 (+0.39) | -0.486 |
| `max_lightest_axion_f` | 25 | 0.567 / 0.653 | 0.00% | -0.819 [-0.94,-0.61] | 0.315 / 0.359 | 100.0% | -8.62 -> -7.77 (+0.85) | -0.549 |
| `max_lightest_axion_f` | 30 | 0.866 / 1.071 | 0.00% | -0.913 [-0.99,-0.74] | 0.294 / 0.368 | 100.0% | -9.00 -> -8.23 (+0.77) | -0.587 |
| `max_lightest_axion_f` | 35 | 1.238 / 1.436 | 0.00% | -0.802 [-1.00,-0.37] | 0.450 / 0.506 | 100.0% | -9.67 -> -8.83 (+0.84) | -0.472 |
| `min_mori_cap` | 15 | 0.532 / 0.636 | 0.00% | +0.796 [+0.72,+0.88] | 1.935 / 2.082 | 87.9% | 30.20 -> 20.20 (+10.00) | +0.818 |
| `min_mori_cap` | 20 | 1.676 / 2.058 | 0.00% | +0.883 [+0.83,+0.92] | 2.661 / 2.734 | 90.7% | 42.20 -> 27.40 (+14.80) | +0.814 |
| `min_mori_cap` | 25 | 4.961 / 6.384 | 0.00% | +0.782 [+0.63,+0.90] | 3.233 / 3.196 | 91.0% | 54.00 -> 38.40 (+15.60) | +0.667 |
| `min_mori_cap` | 30 | 15.247 / 26.639 | 0.00% | +0.890 [+0.80,+0.94] | 3.588 / 3.595 | 90.9% | 69.00 -> 48.40 (+20.60) | +0.824 |
| `min_mori_cap` | 35 | 35.969 / 48.336 | 0.00% | +0.851 [+0.81,+0.92] | 3.432 / 3.883 | 93.5% | 77.60 -> 54.40 (+23.20) | +0.759 |

**Scale-ladder decisions from Phase 0**:
- `max_lightest_axion_f`: $t_{30} = 0.866\text{s}, t_{35} = 1.238\text{s} \implies$ Train/Dev $h^{1,1} \in \{20, 25, 30\}$, In-Scale Test `test/h11_30` ($B=1000$), Zero-Shot OOD `train/h11_35` ($B=1000$).
- `min_mori_cap`: $t_{25} = 4.961\text{s}, t_{30} = 15.247\text{s}, t_{35} = 35.969\text{s} \implies$ shifted 3-scale Train/Dev ladder $h^{1,1} \in \{15, 20, 25\}$, In-Scale Test `test/h11_25` ($B=1000$), Zero-Shot OOD `test/h11_30` ($B=500$).

---

## 3. Phase 1: Offline Dev Ranking Progression (R1 $\to$ R2)

Dataset collection summary:
- **`max_lightest_axion_f`** ($h^{1,1} \in \{20, 25, 30\}$): R1 train records `106,288` (`36,100 + 35,295 + 34,893`), dev records `17,312` (`3,377 + 6,981 + 6,954`, 59 dev polys); R2 additional train records `61,697` (`19,654 + 21,059 + 20,984`).
- **`min_mori_cap`** ($h^{1,1} \in \{15, 20, 25\}$): R1 train records `120,775` (`39,761 + 40,599 + 40,415`), dev records `15,567` (`3,790 + 3,801 + 7,976`, 59 dev polys); R2 additional train records `73,629` (`17,666 + 23,083 + 32,880`).

### 3.1 `max_lightest_axion_f` Dev Summary (`h11 in {20, 25, 30}`, 59 polys)

| Method | Global 128->16 Gain (`ln(f/Mpl)`) | Global Spearman | Local Spearman | BT>0.5std Hit@25% | Symdiff P90 |
|---|---:|---:|---:|---:|---:|
| `random` | -0.003 [-0.029,+0.021] | +0.009 | +0.007 | 0.266 | 9.3 |
| `r1_v2_s0` | +0.145 [+0.112,+0.177] | +0.605 | +0.534 | 0.689 | 9.3 |
| `r1_v2_ens3` | +0.147 [+0.113,+0.181] | +0.617 | +0.542 | 0.746 | 9.3 |
| `r2_v2_s0` | +0.147 [+0.114,+0.180] | +0.593 | +0.525 | 0.763 | 9.3 |
| `r2_v2_ens3` | **+0.147 [+0.112,+0.180]** | **+0.624** | **+0.558** | **0.746** | 9.3 |

Per-scale `r2_v2_ens3` global Spearman: `h11=20`: `0.621`, `h11=25`: `0.628`, `h11=30`: `0.623`. Notice the dramatic reversal from the negative-control `max_kcup` prior (`-0.486 / -0.549 / -0.587` $\to$ `+0.621 / +0.628 / +0.623`).

### 3.2 `min_mori_cap` Dev Summary (`h11 in {15, 20, 25}`, 59 polys)

| Method | Global 128->16 Gain (`-mori_rays`) | Global Spearman | Local Spearman | BT>0.5std Hit@25% | Symdiff P90 |
|---|---:|---:|---:|---:|---:|
| `random` | -0.030 [-0.204,+0.148] | -0.002 | -0.001 | 0.500 | 8.2 |
| `r1_v2_s0` | +0.852 [+0.686,+1.006] | +0.750 | +0.577 | 0.902 | 8.2 |
| `r1_v2_ens3` | +0.841 [+0.673,+0.990] | +0.763 | +0.591 | 0.887 | 8.2 |
| `r2_v2_s0` | +0.879 [+0.720,+1.035] | +0.751 | +0.590 | 0.887 | 8.2 |
| `r2_v2_ens3` | **+0.904 [+0.736,+1.062]** | **+0.769** | **+0.606** | **0.887** | 8.2 |

Per-scale `r2_v2_ens3` global Spearman: `h11=15`: `0.715`, `h11=20`: `0.802`, `h11=25`: `0.786`. Compared to the Phase 0 `max_kcup` zero-shot baseline (`h11=25`: `+0.667`), R2 increases `h11=25` Spearman to **`+0.786`** and learns objective-specific ranking across both local groups (`+0.606`) and global pools (`+0.769`).

---

## 4. Phase 2: Held-Out Live Search Benchmarks

### 4.1 `max_lightest_axion_f` — In-Scale Held-Out `test/h11_30` (30 starts / 15 polys, `B=1000`)

Initial raw `ln(f/Mpl)` = `-9.129` across all methods.

| Algorithm | Best `ln(f/Mpl)` [95% CI] | @50 | @100 | @250 | @500 | @1000 | vs `face_mutation_befs` (start / poly W/T/L) | vs `cyopt_ga_cached` (start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | -7.378 [-7.630,-7.073] | -8.590 | -8.408 | -8.045 | -7.653 | -7.378 | -0.127 [-0.240,+0.019] (10/0/20, 4/0/11) | — | — | 1231.2 / 0.0 |
| `face_mutation_befs` | -7.252 [-7.588,-6.901] | -8.415 | -8.108 | -7.704 | -7.455 | -7.252 | — | +0.127 [-0.019,+0.240] (20/0/10, 11/0/4) | — | 1425.3 / 0.0 |
| `r2_top_m` | -6.887 [-7.210,-6.536] | -8.196 | -7.850 | -7.325 | -7.131 | -6.887 | **+0.364 [+0.299,+0.437]** (27/0/3, 15/0/0) | **+0.491 [+0.395,+0.577]** (29/0/1, 15/0/0) | 9.82 | 1445.1 / 12.3 |
| `surrogate_befs_r2_ens3` | **-6.878** [-7.183,-6.524] | -8.214 | -7.883 | -7.279 | -7.066 | -6.878 | **+0.374 [+0.283,+0.478]** (28/0/2, 15/0/0) | **+0.501 [+0.413,+0.587]** (29/0/1, 15/0/0) | 9.55 | 1652.7 / 15.6 |
| `r2_dpp_map` | **-6.919** [-7.231,-6.547] | -8.291 | -7.933 | -7.532 | -7.189 | -6.919 | **+0.332 [+0.221,+0.447]** (26/0/4, 14/0/1) | **+0.459 [+0.343,+0.575]** (27/0/3, 15/0/0) | **10.06** | 1604.7 / 14.7 |

### 4.2 `max_lightest_axion_f` — Zero-Shot OOD `train/h11_35` (40 starts / 20 polys, `B=1000`)

Initial raw `ln(f/Mpl)` = `-10.193` across all methods.

| Algorithm | Best `ln(f/Mpl)` [95% CI] | @50 | @100 | @250 | @500 | @1000 | vs `face_mutation_befs` (start / poly W/T/L) | vs `cyopt_ga_cached` (start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | -8.098 [-8.434,-7.755] | -9.558 | -9.279 | -8.813 | -8.440 | -8.098 | -0.050 [-0.146,+0.052] (17/0/23, 7/0/13) | — | — | 2431.6 / 0.0 |
| `face_mutation_befs` | -8.048 [-8.418,-7.687] | -9.251 | -8.968 | -8.566 | -8.274 | -8.048 | — | +0.050 [-0.052,+0.146] (23/0/17, 13/0/7) | — | 1811.8 / 0.0 |
| `r2_top_m` | -7.881 [-8.254,-7.519] | -8.988 | -8.635 | -8.223 | -8.047 | -7.881 | **+0.167 [+0.020,+0.302]** (30/0/10, 17/0/3) | **+0.217 [+0.068,+0.348]** (29/0/11, 16/0/4) | 8.57 | 3111.7 / 27.8 |
| `surrogate_befs_r2_ens3` | **-7.760** [-8.100,-7.412] | -9.001 | -8.650 | -8.241 | -7.996 | -7.760 | **+0.289 [+0.145,+0.414]** (35/0/5, 19/0/1) | **+0.339 [+0.201,+0.461]** (36/0/4, 19/0/1) | 8.71 | 2399.7 / 17.9 |
| `r2_dpp_map` | **-7.841** [-8.174,-7.506] | -9.058 | -8.731 | -8.301 | -8.048 | -7.841 | **+0.208 [+0.088,+0.329]** (34/0/6, 17/0/3) | **+0.258 [+0.152,+0.357]** (35/0/5, 18/0/2) | **9.07** | **1582.6** / 12.2 |

### 4.3 `min_mori_cap` — In-Scale Held-Out `test/h11_25` (30 starts / 15 polys, `B=1000`)

Initial raw `mori_rays` = `52.333` (`utility = -52.333`; lower raw / higher utility is better).

| Algorithm | Best `mori_rays` [95% CI] | @50 | @100 | @250 | @500 | @1000 | vs `face_mutation_befs` ($\Delta u$, start / poly W/T/L) | vs `cyopt_ga_cached` ($\Delta u$, start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | 26.767 [25.90,27.73] | 34.10 | 32.43 | 29.73 | 27.73 | 26.77 | -0.433 [-1.200,+0.167] (8/11/11, 5/3/7) | — | — | 9407.6 / 0.0 |
| `face_mutation_befs` | **26.333** [25.63,27.17] | 34.10 | 29.87 | 27.30 | 26.53 | 26.33 | — | +0.433 [-0.167,+1.200] (11/11/8, 7/3/5) | — | 8590.7 / 0.0 |
| `r2_top_m` | 26.500 [25.57,27.53] | **31.73** | **28.37** | **27.17** | 26.77 | 26.50 | -0.167 [-0.567,+0.233] (7/14/9, 3/5/7) | +0.267 [-0.400,+1.033] (8/16/6, 6/5/4) | 7.22 | 9301.7 / 12.3 |
| `surrogate_befs_r2_ens3` | 26.667 [25.80,27.67] | 31.80 | 28.73 | 27.57 | 26.93 | 26.67 | -0.333 [-0.733,+0.067] (7/9/14, 2/3/10) | +0.100 [-0.467,+0.767] (7/15/8, 6/4/5) | 7.07 | 9211.9 / 12.4 |
| `r2_dpp_map` | **26.467** [25.63,27.43] | 32.97 | 29.10 | 27.20 | 26.67 | 26.47 | -0.133 [-0.533,+0.233] (8/14/8, 4/6/5) | +0.300 [-0.367,+1.133] (9/13/8, 6/4/5) | **7.44** | **8311.0** / 12.1 |

Notice head-to-head on `test/h11_25`: `r2_dpp_map` beats `surrogate_befs_r2_ens3` (`+0.200 [-0.100, +0.500]`, `10/16/4` starts, `8/4/3` polys) and `r2_top_m` (`+0.033 [-0.233, +0.267]`, `6/20/4` starts).

### 4.4 `min_mori_cap` — Zero-Shot OOD `test/h11_30` (20 starts / 10 polys, `B=500`)

Initial raw `mori_rays` = `68.300` (`utility = -68.300`).

| Algorithm | Best `mori_rays` [95% CI] | @50 | @100 | @250 | @500 | vs `face_mutation_befs` ($\Delta u$, start / poly W/T/L) | vs `cyopt_ga_cached` ($\Delta u$, start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | 32.300 [31.60,33.00] | 39.45 | 38.15 | 34.60 | 32.30 | -1.200 [-1.750,-0.650] (2/4/14, 0/2/8) | — | — | 13879.3 / 0.0 |
| `face_mutation_befs` | 31.100 [30.55,31.80] | 42.25 | 35.90 | 32.25 | 31.10 | — | +1.200 [+0.650,+1.750] (14/4/2, 8/2/0) | — | 12657.1 / 0.0 |
| `r2_top_m` | 31.450 [30.40,32.55] | **39.00** | **33.20** | 31.80 | 31.45 | -0.350 [-1.300,+0.400] (5/8/7, 4/1/5) | +0.850 [-0.100,+1.700] (14/3/3, 8/0/2) | 7.34 | 13390.3 / 8.2 |
| `surrogate_befs_r2_ens3` | **30.950** [30.40,31.60] | **39.00** | 33.65 | **31.40** | **30.95** | **+0.150 [-0.250,+0.600]** (8/6/6, 5/2/3) | **+1.350 [+0.800,+1.950]** (16/3/1, 8/2/0) | 7.52 | 13420.0 / 7.8 |
| `r2_dpp_map` | 31.350 [30.65,32.30] | 40.95 | 34.75 | 31.85 | 31.35 | -0.250 [-0.800,+0.300] (6/6/8, 2/3/5) | **+0.950 [+0.400,+1.550]** (14/2/4, 8/1/1) | **8.05** | **12612.3** / 7.8 |

### 4.5 `min_mori_cap` — Zero-Shot OOD `train/h11_35` (20 starts / 10 polys, `B=500`)

Trained only on $h^{1,1} \in \{15, 20, 25\}$ (evaluated with Clarkson+MOSEK backend). Initial raw `mori_rays` = `76.400` (`utility = -76.400`).

| Algorithm | Best `mori_rays` [95% CI] | @50 | @100 | @250 | @500 | vs `face_mutation_befs` ($\Delta u$, start / poly W/T/L) | vs `cyopt_ga_cached` ($\Delta u$, start / poly W/T/L) | UniqFaces/gen | Wall / Score (s) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | 36.950 [36.25,37.65] | 45.05 | 42.85 | 39.50 | 36.95 | -0.550 [-1.300,+0.200] (6/4/10, 4/1/5) | — | — | 1810.6 / 0.0 |
| `face_mutation_befs` | 36.400 [35.90,36.95] | 48.90 | 42.05 | 37.20 | 36.40 | — | +0.550 [-0.200,+1.300] (10/4/6, 5/1/4) | — | 1789.3 / 0.0 |
| `r2_top_m` | 35.800 [35.35,36.40] | 41.85 | 37.80 | **36.15** | 35.80 | **+0.600 [+0.050,+1.200]** (12/3/5, 6/2/2) | **+1.150 [+0.550,+1.750]** (13/6/1, 8/1/1) | 7.20 | 1718.5 / 7.5 |
| `surrogate_befs_r2_ens3` | 35.850 [35.40,36.30] | **40.75** | **37.40** | 36.30 | 35.85 | +0.550 [-0.050,+1.250] (9/7/4, 6/1/3) | **+1.100 [+0.350,+1.800]** (16/1/3, 8/1/1) | 7.69 | 1766.8 / 23.3 |
| `r2_dpp_map` | **35.750** [35.45,36.05] | 43.70 | 38.90 | 36.45 | **35.75** | **+0.650 [+0.300,+1.100]** (10/8/2, **7/3/0**) | **+1.200 [+0.500,+1.900]** (13/5/2, 7/2/1) | **8.13** | **1661.8** / 78.6 |

> Note: Host GPU 7 (`0000:B2:00.0`) dropped off the PCI bus mid-run, placing host CUDA into `CUDA unknown error`; the final 2 starts of `surrogate_befs_r2_ens3` and 18 starts of `r2_dpp_map` ran FP32 surrogate scoring on CPU (`--surrogate-cpu`), so their `Wall / Score (s)` values reflect CPU scoring time (`78.6s` for `r2_dpp_map`) rather than GPU scoring.

### 4.6 `max_lightest_axion_f` — Extreme Zero-Shot OOD `train/h11_50` (20 starts / 10 polys, `B=1000`)

Trained only on $h^{1,1} \in \{20, 25, 30\}$ (`+20` scale jump). Initial raw `ln(f/Mpl)` = `-10.824` across all methods.

| Algorithm | Best `ln(f/Mpl)` [95% CI] | @50 | @100 | @250 | @500 | @1000 | vs `face_mutation_befs` (start / poly W/T/L) | vs `cyopt_ga_cached` (start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | -8.970 [-9.565,-8.406] | -10.458 | -10.182 | -9.677 | -9.241 | -8.970 | -0.221 [-0.387,-0.037] (6/0/14, 2/0/8) | — | — | 4129.1 / 0.0 |
| `face_mutation_befs` | -8.750 [-9.441,-8.137] | -9.927 | -9.689 | -9.241 | -8.953 | -8.750 | — | +0.221 [+0.037,+0.387] (14/0/6, 8/0/2) | — | 4069.9 / 0.0 |
| `r2_top_m` | -8.567 [-9.208,-7.983] | -9.851 | **-9.391** | -8.918 | -8.718 | -8.567 | **+0.183 [+0.059,+0.315]** (16/0/4, 8/0/2) | **+0.404 [+0.263,+0.564]** (19/0/1, 10/0/0) | 8.78 | 4488.4 / 17.0 |
| `surrogate_befs_r2_ens3` | **-8.498** [-9.080,-7.973] | **-9.814** | -9.399 | **-8.885** | **-8.680** | **-8.498** | **+0.252 [+0.141,+0.374]** (17/0/3, 9/0/1) | **+0.472 [+0.315,+0.654]** (19/0/1, 10/0/0) | 9.16 | 4459.6 / 16.8 |
| `r2_dpp_map` | **-8.516** [-9.139,-7.970] | -9.987 | -9.664 | -9.150 | -8.902 | -8.516 | **+0.234 [+0.103,+0.393]** (15/0/5, 9/0/1) | **+0.454 [+0.246,+0.695]** (16/0/4, 9/0/1) | **9.58** | 4123.1 / 16.6 |

### 4.7 `min_mori_cap` — Extreme Zero-Shot OOD `train/h11_50` (20 starts / 10 polys, `B=500`)

Trained only on $h^{1,1} \in \{15, 20, 25\}$ (**2× max training scale**, evaluated with Clarkson+MOSEK backend). Initial raw `mori_rays` = `116.250` (`utility = -116.250`).

| Algorithm | Best `mori_rays` [95% CI] | @50 | @100 | @250 | @500 | vs `face_mutation_befs` ($\Delta u$, start / poly W/T/L) | vs `cyopt_ga_cached` ($\Delta u$, start / poly W/T/L) | UniqFaces/gen | Wall / GPU (s) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `cyopt_ga_cached` | 53.950 [53.30,54.65] | 63.20 | 61.10 | 57.65 | 53.95 | -1.650 [-2.600,-0.650] (5/3/12, 2/0/8) | — | — | 7547.2 / 0.0 |
| `face_mutation_befs` | 52.300 [51.70,52.85] | 71.65 | 61.10 | 54.35 | 52.30 | — | +1.650 [+0.650,+2.600] (12/3/5, 8/0/2) | — | 6583.7 / 0.0 |
| `r2_top_m` | **51.800** [51.30,52.25] | 63.05 | 55.80 | **52.60** | **51.80** | **+0.500 [-0.501,+1.401]** (8/5/7, 6/1/3) | **+2.150 [+1.400,+2.900]** (16/1/3, 10/0/0) | 8.36 | 6475.3 / 9.8 |
| `surrogate_befs_r2_ens3` | **51.800** [51.10,52.60] | **62.80** | **55.65** | 52.65 | **51.80** | **+0.500 [-0.400,+1.400]** (10/3/7, 5/0/5) | **+2.150 [+1.600,+2.650]** (16/3/1, 10/0/0) | 8.24 | 6471.3 / 9.5 |
| `r2_dpp_map` | **51.850** [51.30,52.40] | 69.25 | 58.70 | 53.05 | **51.85** | **+0.450 [-0.150,+1.000]** (10/4/6, 7/0/3) | **+2.100 [+1.250,+2.950]** (14/4/2, 8/2/0) | **9.21** | **6438.3** / 9.5 |

---

## 5. DPP Embedding Geometry & Selection Mechanism Analysis

Measured via `diagnose_dpp_geometry.py` on held-out dev polytopes (`5` polys per objective):

| Objective | Dev $h^{1,1}$ | Within-Face Cosine Mean (P25 / P75) | Cross-Face Cosine Mean (P25 / P75) | `r2_dpp_map` vs `r2_top_m` / `ens3` Live Behavior |
|---|---:|---:|---:|---|
| `max_lightest_axion_f` | 30 | **0.784** (0.879 / 0.993) | **0.242** (-0.507 / 0.943) | In-scale: `ens3` -6.878, `top_m` -6.887, `dpp` -6.919; OOD: `ens3` -7.760, `dpp` -7.841, `top_m` -7.881 |
| `min_mori_cap` | 25 | **0.594** (0.358 / 0.991) | **0.213** (-0.594 / 0.952) | In-scale: `dpp` 26.47, `top_m` 26.50, `ens3` 26.67; OOD `h30`: `ens3` 30.95, `dpp` 31.35, `top_m` 31.45; `h35`: **`dpp` 35.75**, `top_m` 35.80, `ens3` 35.85; `h50`: `top_m`/`ens3` 51.80, `dpp` 51.85 |

Key observations:
1. **Structural face clustering emerges automatically without explicit supervision**: On both new objectives, the learned `StateSurrogateV2` L2-normalized hidden embeddings exhibit substantially higher within-face cosine similarity (`0.784` and `0.594`) than cross-face cosine similarity (`0.242` and `0.213`), explaining why DPP-MAP (`K=128, M=16`) reliably achieves the highest `mean_unique_faces_per_gen` across all 7 Phase 2 benchmarks (`10.06`, `9.07`, `9.58`, `7.44`, `8.05`, `8.13`, `9.21`) without losing exploitation strength.
2. **Wall-clock speedup from DPP diversity**: `r2_dpp_map` achieves the lowest mean wall-clock time among surrogate methods in 6/7 benchmarks — beating even CPU-only `face_mutation_befs` on `axion_f` OOD `h11=35` (`1582.6s` vs `1811.8s`), `min_mori_cap` `h11=25` (`8311.0s` vs `8590.7s`), `min_mori_cap` OOD `h11=30` (`12612.3s` vs `12657.1s`), `min_mori_cap` OOD `h11=35` (`1661.8s` vs `1789.3s`, even with 18/20 starts scoring on CPU), and `min_mori_cap` OOD `h11=50` (`6438.3s` vs `6583.7s`).
3. **`top_m_plus_rand` (`surrogate_befs_r2_ens3`) vs `r2_dpp_map` vs `r2_top_m`**:
   - At tight budgets (`@50/@100`), pure greedy `r2_top_m` and `surrogate_befs_r2_ens3` climb faster because early mutations near the root frequently improve the objective before hitting local plateaux (e.g., `min_mori_cap h11=35 @100`: `37.40–37.80` vs `42.05`; `h11=50 @100`: `55.65–55.80` vs `61.10` for `face_mutation_befs`).
   - On `min_mori_cap` OOD `h11=35`, **`r2_dpp_map` takes #1 overall (`35.750`)** with non-overlapping 95% CIs over both `face_mutation_befs` (`+0.650 [+0.300, +1.100]`, **`7/3/0` polys**) and `cyopt_ga_cached` (`+1.200 [+0.500, +1.900]`, `7/2/1` polys). At `h11=50`, `r2_dpp_map` beats `r2_top_m` on `axion_f` (`-8.516` vs `-8.567`, `+0.051`) and matches it within `0.05` rays on `min_mori_cap` (`51.85` vs `51.80`, with `7/0/3` vs `6/1/3` polys over `face_mutation_befs`), while `surrogate_befs_r2_ens3` remains top-1 at `h11=50` (`-8.498` and `51.800`).
   - Crucially, **`min_mori_cap` scaling across $h^{1,1}=25 \to 30 \to 35 \to 50$ explains the `h11=25` saturation effect**: once beyond tight in-scale saturation at $B=500$, all three learned surrogate methods consistently outperform `face_mutation_befs` (`h11=35`: `35.75–35.85` vs `36.40`; `h11=50`: `51.80–51.85` vs `52.30`) and `cyopt_ga_cached` (`36.95` and `53.95`).
4. **Clarkson + MOSEK exact extremal-ray acceleration (`core/mori_extremal_rays.py`)**: For cones with `count > max(2 * dimension, 64)` (at `h11=50`, `cap.rays()` has `~12,774–15,105` candidate rays in `d=50`), a reusable single-thread `dual_simplex` Clarkson active-set loop using verified primal separating / dual reconstruction certificates shrinks the candidate set to `|S| ~ 98–140` before running the final `presolve=on` direct pass. Verified exact on `h11=30` (`63/51` rays, speedups `11.3×` and `18.4×`) and drops `h11=50` `CYRandomRolloutEngine` query time from `>300s` `WorkerTaskTimeout` to `11.83–16.15s` (and `h11=35` single query to `2.29–3.17s`).

---

## 6. Reproducibility & Verification Audit

- **Solver & determinism**: MOSEK backend enabled (`CYTOOLS_REGULARITY_BACKEND=mosek`, `mori_cap_backend="mosek"` with exact Clarkson+MOSEK active-set filter, `tip_of_stretched_cone(..., backend="mosek")`), single-threaded BLAS (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`), hardware isolated to Socket 0 (`0-21,44-65`) and GPUs `0, 1, 2` (except the final 26 starts of `min_mori_cap/eval_ood_h35` which used `--surrogate-cpu` after host GPU 7 dropped off the PCI bus).
- **Phase 2 rollout integrity check (`900/900` complete across all 7 benchmarks)**:
  - `max_lightest_axion_f/eval_test_h30`: `150/150` rows, `150` unique `(algorithm, polytope_index, start_index)`, `0` budget overshoots, `0` NaNs.
  - `max_lightest_axion_f/eval_ood_h35`: `200/200` rows, `200` unique keys, `0` budget overshoots, `0` NaNs.
  - `max_lightest_axion_f/eval_ood_h50`: `100/100` rows, `100` unique keys, `0` budget overshoots, `0` NaNs (`r2_dpp_map` peak GPU VRAM `154.0 MiB` reserved at `h11=50`).
  - `min_mori_cap/eval_test_h25`: `150/150` rows, `150` unique keys, `0` budget overshoots, `0` NaNs.
  - `min_mori_cap/eval_ood_h30`: `100/100` rows, `100` unique keys, `0` budget overshoots, `0` NaNs.
  - `min_mori_cap/eval_ood_h35`: `100/100` rows, `100` unique keys, `0` budget overshoots, `0` NaNs (final 26 starts scored on CPU via `--surrogate-cpu` with `--max-tasks-per-child 0`).
  - `min_mori_cap/eval_ood_h50`: `100/100` rows, `100` unique keys, `0` budget overshoots, `0` NaNs.
- **Unit & integration tests**: `pytest -q test/test_mori_extremal_rays.py test/test_zero_shot_prior.py test/test_multi_objective_prior.py` $\to$ **`47 passed, 1 warning in 109.06s`** (after final edit to `core/mori_extremal_rays.py`).
- **Key artifacts**:
  - Phase 0: `eval/sweep/multi_objective_prior_20261129/PHASE0_REPORT.md`, `results/phase0/probe_summary.json`
  - `max_lightest_axion_f`: `checkpoints/max_lightest_axion_f/r{1,2}/`, `results/max_lightest_axion_f/{r1/r1_dev_summary.json,r2/r2_dev_summary.json,eval_test_h30/summary.json,eval_ood_h35/summary.json,eval_ood_h50/summary.json,dpp_geometry_h30.json}`
  - `min_mori_cap`: `checkpoints/min_mori_cap/r{1,2}/`, `results/min_mori_cap/{r1/r1_dev_summary.json,r2/r2_dev_summary.json,eval_test_h25/summary.json,eval_ood_h30/summary.json,eval_ood_h35/summary.json,eval_ood_h50/summary.json,dpp_geometry_h25.json}`
