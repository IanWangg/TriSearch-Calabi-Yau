# Concern 1 Study: Principled Batch Acquisition vs `rand = 2` Safeguard

**Date:** 2026-11-28  
**Shared Surrogate Ensemble:** `r2_v2_s{0,1,2}.pt` (`StateSurrogateV2` `v2_circuits_pd`, 3-seed ensemble)  
**Shared Pool Settings:** `pool_size = 128`, `mutations_per_parent = 16`, `budget_overshoot == 0`  
**Implementation:** [`eval/algorithm/surrogate_face_befs.py`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/algorithm/surrogate_face_befs.py)  
**Configs:** [`concern1_dev_h30_specs.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/configs/concern1_dev_h30_specs.json), [`concern1_finalists_specs.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/configs/concern1_finalists_specs.json)

---

## 1. Motivation & Pool Geometry Diagnosis

On real $h^{1,1}=30$ single-face mutation pools (`K = 128` drawn across $22\text{--}26$ mutable 2-faces), pure greedy `top_m` (`M = 16`) concentrates all 16 MOSEK volume queries onto only **1 to 4 mutable 2-faces** (e.g., `[12, 4]`, `[6, 5, 3, 2]`, or `[16]` on a single face). Meanwhile, the L2-normalized parent-child perturbation representation $\Delta \hat{\psi}_i = \operatorname{norm}(e(s'_i) - e(s_{\text{parent}}))$ exhibits cosine similarity **`0.78–0.90` within the same 2-face** versus **`0.02–0.44` across distinct 2-faces**.

We evaluated three principled replacements for the heuristic `top_m_plus_rand` (`14 top + 2 uniform random`):

1. **Scheme A (`plackett_luce`) — Adaptive-ESS Plackett-Luce / Gumbel-Top-$M$:**  
   Calibrates temperature $\tau^* > 0$ per pool by bisection so $\operatorname{ESS}(\tau^*) = 1 / \sum_i p_i(\tau^*)^2 = 2M$ (strictly affine-scale invariant), then draws $M$ items without replacement via Gumbel-Top-$M$.
2. **DPP (`dpp_map` & `kdpp_orth`) — Quality-Diversity Determinantal Point Process:**  
   Constructs an SPD Gaussian RBF similarity kernel $S_{ij} = \exp(-\|\Delta \hat{\psi}_i - \Delta \hat{\psi}_j\|_2^2 / 2\sigma^2)$ ($\sigma = 0.7$) on parent-child perturbation embeddings:
   - **`r2_dpp_map` (`selection_rule="dpp"`):** Exact $O(M^2 F)$ Cholesky greedy MAP inference maximizing $\sum_{i \in Y} s_i + \lambda \log \det(S_{YY})$ ($\lambda = 1.0$, corresponding to unweighted $\log \det(L_Y)$ on unit-standardized scores).
   - **`r2_kdpp_orth` (`selection_rule="kdpp", dpp_orth_score=True`):** Exact stochastic $k$-DPP sampling $P(Y) \propto \det(L_Y)$ using ESS-calibrated quality $q_i = \exp(s_i / 2\tau^*)$ and score-orthogonalized perturbations $P_{s^\perp}\Delta \psi$ so high-scoring mutations on *distinct* faces are not penalized for sharing the 1D quality direction.
3. **Face-Stratified Constraint (`face_strat_c1`) — Partition Matroid Optimization:**  
   Exact Rado-Edmonds greedy optimization over the partition matroid $\{Y : |Y \cap \mathcal{F}_u| \le c, |Y| \le M\}$ ($c = 1$ with automatic tier waterfall when unique feasible faces $< M$).

---

## 2. Benchmark 1: Dev Sweep (`dev/h11_30`, 20 Paired Starts / 10 Polytopes, `budget = 300`)

Source: [`results/concern1_dev_h30/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/concern1_dev_h30/summary.json)

| Method | `best_lnV` `[95% CI]` | `@100` | `@250` | Unique Faces / Gen | vs `face_mutation_befs` (`95% CI`, Start, Poly) | vs `r2_top_m_plus_rand2` (`95% CI`, Start, Poly) |
|---|---:|---:|---:|---:|---|---|
| `face_mutation_befs_random128` | `17.817 [17.235, 18.397]` | `15.50` | `17.54` | — | `-0.946 [-2.071, -0.113]` (`8/0/12`, `4/0/6`) | `-1.188 [-1.925, -0.423]` (`5/0/15`, `2/0/8`) |
| `face_mutation_befs` | `18.763 [17.921, 19.681]` | `16.49` | `18.38` | — | `—` | `-0.242 [-1.078, +0.676]` (`8/0/12`, `2/0/8`) |
| `r2_top_m_plus_rand2` (`14+2`) | `19.005 [18.270, 19.889]` | `17.30` | `18.66` | `8.18` | `+0.242 [-0.676, +1.078]` (`12/0/8`, `8/0/2`) | `—` |
| `r2_plackett_luce` (Scheme A) | `19.146 [18.682, 19.717]` | `17.35` | `19.00` | `8.16` | `+0.383 [-0.339, +1.046]` (`13/0/7`, `6/0/4`) | `+0.141 [-0.341, +0.580]` (`11/0/9`, `6/0/4`) |
| `r2_kdpp` (un-orth) | `19.197 [18.535, 19.881]` | `16.60` | `18.87` | `8.64` | `+0.434 [-0.264, +1.088]` (`14/0/6`, `6/0/4`) | `+0.192 [-0.558, +0.843]` (`12/0/8`, `7/0/3`) |
| `r2_top_m` (`rand=0`) | `19.268 [18.691, 19.785]` | **`17.85`** | `19.16` | `7.51` | `+0.505 [-0.231, +1.180]` (`12/0/8`, `6/0/4`) | `+0.263 [-0.416, +0.890]` (`12/0/8`, `7/0/3`) |
| `r2_face_strat_c2` (`cap=2`) | `19.348 [18.569, 20.184]` | `17.50` | `19.11` | `10.68` | `+0.585 [-0.568, +1.454]` (`15/0/5`, `7/0/3`) | `+0.343 [-0.156, +0.808]` (`14/0/6`, `7/0/3`) |
| `r2_dpp_orth` (`lam=0.5`) | `19.405 [18.711, 20.199]` | `17.67` | `19.29` | `8.00` | `+0.642 [-0.435, +1.517]` (**`16/0/4`**, `8/0/2`) | **`+0.400 [+0.108, +0.709]`** (`13/0/7`, `7/0/3`) |
| **`r2_kdpp_orth`** ($k$-DPP) | **`19.629 [18.691, 20.579]`** | `17.30` | `19.40` | `8.43` | `+0.866 [-0.144, +1.876]` (`12/0/8`, `8/0/2`) | `+0.624 [-0.051, +1.468]` (`14/0/6`, `7/0/3`) |
| **`r2_face_strat_c1`** (`cap=1`) | **`19.657 [19.009, 20.377]`** | `17.77` | **`19.43`** | **`13.87`** | `+0.894 [-0.175, +1.847]` (`14/0/6`, `8/0/2`) | `+0.652 [-0.148, +1.281]` (`15/0/5`, **`9/0/1`**) |
| **`r2_dpp_map`** (MAP-DPP) | **`19.685 [18.847, 20.481]`** | `16.99` | `19.35` | `8.83` | **`+0.922 [+0.060, +1.759]`** (`13/0/7`, `8/0/2`) | **`+0.680 [+0.214, +1.180]`** (`14/0/6`, `6/0/4`) |

---

## 3. Benchmark 2: Held-Out Test (`test/h11_30`, 30 Paired Starts / 15 Polytopes, `budget = 1000`)

Source: [`results/concern1_test_h30/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/concern1_test_h30/summary.json)

| Method | `best_lnV` `[95% CI]` | `@100` | `@250` | `@500` | vs `face_mutation_befs` (`95% CI`, Start, Poly) | vs `cyopt_ga_cached` (`95% CI`, Start, Poly) | vs `rand=2` (`95% CI`, Poly) |
|---|---:|---:|---:|---:|---|---|---|
| `cyopt_ga` | `18.513 [17.735, 19.267]` | `15.55` | `16.47` | `17.69` | `-0.820 [-1.463, -0.223]` (`9/0/21`, `7/0/8`) | `-1.276 [-1.723, -0.863]` (`4/0/26`, `1/0/14`) | `-1.524` (`1/0/14`) |
| `best_first` | `18.519 [17.810, 19.152]` | `12.84` | `15.31` | `17.27` | `-0.813 [-1.265, -0.402]` (`9/0/21`, `2/0/13`) | `-1.270 [-1.721, -0.802]` (`5/0/25`, `2/0/13`) | `-1.518` (`1/0/14`) |
| `face_mutation_befs` | `19.332 [18.659, 19.928]` | `16.15` | `17.75` | `18.62` | `—` | `-0.456 [-0.954, +0.118]` (`14/0/16`, `5/0/10`) | `-0.704` (`3/0/12`) |
| `face_mutation_befs_randomK` | `19.739 [18.961, 20.427]` | `15.79` | `17.65` | `18.89` | `+0.407 [-0.034, +0.842]` (`18/0/12`, `10/0/5`) | `-0.049 [-0.646, +0.541]` (`16/0/14`, `6/0/9`) | `-0.297` (`5/0/10`) |
| `cyopt_ga_cached` | `19.788 [18.930, 20.588]` | `15.73` | `16.96` | `18.36` | `+0.456 [-0.118, +0.954]` (`16/0/14`, `10/0/5`) | `—` | `-0.248` (`6/0/9`) |
| `r2_top_m` (`rand=0`) | `20.020 [19.011, 21.070]` | **`17.34`** | `18.71` | `19.45` | `+0.688 [+0.035, +1.343]` (`19/0/11`, `10/0/5`) | `+0.231 [-0.419, +0.804]` (`17/0/13`, `8/0/7`) | `-0.017 [-0.480, +0.445]` (`7/1/7`) |
| `surrogate_befs_r2_ens3` (`rand=2`) | `20.036 [19.045, 20.919]` | `17.05` | `18.87` | `19.54` | `+0.704 [+0.239, +1.149]` (`19/0/11`, `12/0/3`) | `+0.248 [-0.258, +0.778]` (`17/0/13`, `9/0/6`) | `—` |
| **`r2_face_strat_c1`** | **`20.072 [19.199, 20.807]`** | `16.93` | `18.68` | `19.86` | **`+0.739 [+0.298, +1.157]`** (`19/0/11`, `12/0/3`) | `+0.283 [-0.186, +0.804]` (**`21/0/9`**, `8/0/7`) | `+0.035 [-0.392, +0.368]` (`10/0/5`) |
| **`r2_kdpp_orth`** | **`20.147 [19.199, 21.064]`** | `17.04` | **`18.93`** | `19.70` | **`+0.815 [+0.332, +1.288]`** (`19/0/11`, `12/0/3`) | `+0.359 [-0.066, +0.793]` (`18/0/12`, `9/0/6`) | `+0.111 [-0.227, +0.460]` (`9/0/6`) |
| **`r2_plackett_luce`** | **`20.198 [19.206, 21.121]`** | `16.92` | `18.62` | `19.49` | **`+0.866 [+0.312, +1.379]`** (**`24/0/6`**, `11/0/4`) | `+0.410 [-0.291, +1.044]` (**`21/0/9`**, `11/0/4`) | `+0.162 [-0.266, +0.565]` (`10/0/5`) |
| **`r2_dpp_map`** | **`20.496 [19.628, 21.299]`** | `16.72` | `18.79` | **`19.93`** | **`+1.163 [+0.734, +1.621]`** (**`25/0/5`**, **`13/0/2`**) | **`+0.707 [+0.097, +1.329]`** (`18/0/12`, `11/0/4`) | **`+0.459 [-0.058, +1.066]`** (`10/0/5`) |

---

## 4. Benchmark 3: Zero-Shot OOD Extrapolation (`train/h11_35`, 40 Paired Starts / 20 Unseen Polytopes, `budget = 1000`)

Source: [`results/concern1_ood_h35/summary.json`](file:///home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124/results/concern1_ood_h35/summary.json)

| Method | `best_lnV` `[95% CI]` | `@100` | `@250` | `@500` | vs `face_mutation_befs` (`95% CI`, Start, Poly) | vs `cyopt_ga_cached` (`95% CI`, Start, Poly) | vs `r2_top_m` (`95% CI`, Poly) |
|---|---:|---:|---:|---:|---|---|---|
| `best_first` | `21.382 [20.498, 22.320]` | `14.45` | `17.19` | `19.76` | `-2.098 [-2.942, -1.294]` (`9/0/31`, `3/0/17`) | `-1.586 [-2.321, -0.804]` (`9/0/31`, `4/0/16`) | `-2.244 [-2.966, -1.448]` (`3/0/17`) |
| `cyopt_ga` | `21.631 [20.961, 22.302]` | `18.24` | `19.33` | `20.55` | `-1.850 [-2.605, -1.086]` (`7/0/33`, `3/0/17`) | `-1.338 [-1.894, -0.788]` (`10/0/30`, `3/0/17`) | `-1.995 [-2.577, -1.443]` (`0/0/20`) |
| `cyopt_ga_cached` | `22.969 [22.162, 23.799]` | `18.12` | `19.79` | `21.15` | `-0.512 [-1.210, +0.169]` (`16/0/24`, `7/0/13`) | `—` | `-0.657 [-1.170, -0.154]` (`6/0/14`) |
| `face_mutation_befs` | `23.481 [22.662, 24.309]` | `18.77` | `21.04` | `22.41` | `—` | `+0.512 [-0.169, +1.210]` (`24/0/16`, `13/0/7`) | `-0.145 [-0.821, +0.531]` (`11/0/9`) |
| `face_mutation_befs_randomK` | `23.561 [22.864, 24.299]` | `18.54` | `21.12` | `22.34` | `+0.080 [-0.592, +0.742]` (`22/0/18`, `10/0/10`) | `+0.593 [+0.002, +1.222]` (`24/0/16`, `13/0/7`) | `-0.065 [-0.635, +0.578]` (`9/0/11`) |
| `r2_plackett_luce` (Scheme A) | `23.578 [22.853, 24.297]` | `19.74` | `22.10` | `23.02` | `+0.097 [-0.549, +0.766]` (`21/0/19`, `10/0/10`) | `+0.610 [-0.031, +1.291]` (`23/0/17`, `13/0/7`) | `-0.048 [-0.645, +0.502]` (`13/0/7`) |
| `r2_top_m` (`rand=0`) | `23.626 [22.925, 24.392]` | **`20.41`** | `22.11` | `22.76` | `+0.145 [-0.531, +0.821]` (`21/0/19`, `9/0/11`) | `+0.657 [+0.154, +1.170]` (`26/0/14`, `14/0/6`) | `—` |
| `surrogate_befs_r2_ens3` (`rand=2`) | `23.808 [23.087, 24.581]` | `20.38` | `22.39` | `23.15` | `+0.327 [-0.351, +1.012]` (`24/0/16`, `11/0/9`) | `+0.840 [+0.266, +1.398]` (`30/0/10`, `15/0/5`) | `+0.182 [-0.520, +0.873]` (`11/0/9`) |
| **`r2_face_strat_c1`** (`cap=1`) | **`24.140 [23.428, 24.954]`** | `20.24` | `22.40` | **`23.53`** | `+0.659 [-0.133, +1.541]` (`23/0/17`, `10/0/10`) | **`+1.171 [+0.422, +2.044]`** (`26/0/14`, `14/0/6`) | `+0.514 [-0.074, +1.140]` (`12/0/8`) |
| **`r2_kdpp_orth`** ($k$-DPP) | **`24.253 [23.477, 25.096]`** | `20.24` | **`22.52`** | `23.46` | **`+0.772 [+0.210, +1.359]`** (`22/0/18`, **`16/0/4`**) | **`+1.284 [+0.743, +1.851]`** (**`31/0/9`**, **`16/0/4`**) | **`+0.627 [+0.034, +1.202]`** (`14/0/6`) |
| **`r2_dpp_map`** (MAP-DPP) | **`24.295 [23.529, 25.016]`** | `19.46` | `22.21` | `23.32` | **`+0.814 [+0.107, +1.521]`** (`24/0/16`, `14/0/6`) | **`+1.326 [+0.648, +2.079]`** (`29/0/11`, **`16/0/4`**) | **`+0.669 [+0.105, +1.248]`** (**`15/0/5`**) |
