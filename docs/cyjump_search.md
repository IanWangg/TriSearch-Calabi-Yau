# CYJump method names and comparison scope

## Names used in papers, plots and reports

| Display name | Existing identifiers | Meaning |
|---|---|---|
| Uniform Jump | `uniform`, `face_mutation_befs` | Reference baseline. Draw up to 16 unseen single-face changes and evaluate each feasible proposal. |
| Face Quota | `quota`, `quota_r0`, `quota_r1`, `r2_face_strat_c1` | Rank feasible edits by learned score. Take one per face per pass until the batch of 16 fills or all feasible edits fit. |
| Exact Score | `exact_score`, `exact_score_r0`, `exact_score_r1` | Evaluate all feasible proposals in draw order up to the remaining budget. Use measured priorities for the same quota when admitting children to the queue. |
| Random Face Quota | `uniform_face_strat_c1` | The same selection rule with random priorities. |
| Random Pool | `random` in the repeated study, `random_pool` in the original benchmark | Matched proposal-pool control. Sample up to 16 feasible edits uniformly without replacement from up to 128 proposals. |
| Top 16 | `top_16`, `r2_top_m` | Take up to 16 feasible edits with the highest learned scores. |
| CYJump (DPP) | `dpp`, `r2_dpp_map` | Historical selector. The same string can also occur as a seed key. Read the actual selection rule to identify a run. |

In the repeated volume experiment, `_r0` and `_r1` denote base search seeds 0 and 1. Use **Face Quota** as the method name and put the seed in a separate field. Preserve the stored identifiers, filenames and hashes. The earlier `r2_face_strat_c1` runs used their own rollout seed key. They use the same selection policy but are separate trajectories.

## Scope decision

Use **Uniform Jump** as the general reference baseline. Keep matched-pool controls for interpreting the source of a gain. Exclude Flip Quota (`local`) from future comparisons, recommendations and discussion. Its priority was designed for the volume objective. Keep the historical data, audit records and reproduction code intact.

## Paper reporting conventions (updated 2026-12-23)

- **Query budget**: Uniformly report search curves and final performance up to a maximum budget of **500 queries** (`B = 500`, e.g., checkpoints `50, 100, 250, 500`).
- **Uncertainty reporting**: Do **not** report `95% CI` in the manuscript; report **mean and cross-run standard error (`mean ± stderr`)** instead.
- **No R1 / R2 or per-seed splits**: Do not split reported results by R1 vs R2 or by individual random seeds; average across runs and report unified summaries.
- **Single-model framework (updated 2026-12-27)**: `CYJump` uses a **single frozen canonical model** (no multi-seed ensembling) with `Face Quota` (`P = 128`, `K = 16`, `face_cap = 1`, `B = 500`), giving a simpler unified framework with 3x lower neural scoring cost and stronger zero-shot stability at extreme scales (`h = 60`).
- **Manuscript algorithm names & baseline scope**: Keep the established manuscript method names (`CYJump` with `Face Quota`) unchanged and omit all internal development/test model names (e.g., `V2`, `V3`, `TabularMLP`, `local`). Restrict paper baselines/controls strictly to **Uniform Jump**, **Exact Score** (as ablation), and **CYOpt**.

The paper uses Face Quota throughout. The primary comparison uses search seed 0 for 240 paired starts across three objectives. The additional volume comparison pairs 120 Face Quota searches from the [600-run archive](../eval/sweep/icml_revision_20261220/) with [120 Exact Score searches](../eval/sweep/exact_score_20261221/). Sixty of the Face Quota volume searches also occur in the main comparison. On axion and Mori, Exact Score uses exactly the 90 and 60 respective Face Quota starts and the same base seed 0. Each pair shares its initial proposals. Keep the full historical archive available for verification.

## Exact Score baseline

Use **Exact Score** (`exact_score`) to measure what happens when search spends its budget evaluating the feasible pool before applying Face Quota. “Exact” means a measured objective from the same evaluator used by the rest of the benchmark. Numerical tolerances stay unchanged. Let F be the number of feasible proposals and R the remaining query budget when the parent is expanded.

| Operation per parent | Face Quota | Exact Score |
|---|---|---|
| Draw unseen single-face proposals before decoding | Up to 128 | Up to 128 |
| Rank feasible edits by | Frozen single-model score | Measured utility |
| Objective queries charged | min(16, F, R) | min(F, R) |
| Measured children inserted into the frontier | min(16, F, R) | min(16, F, R) |

### Protocol

1. Use the same two starts, face lists, rollout seed convention, deduplication and best-first queue as Face Quota. Exclude the known initial utility from the query budget. Pop the parent with greatest measured utility.
2. Draw up to 128 distinct unseen proposals, choosing a mutable face uniformly and then a different list entry uniformly. Mark all proposals as seen. Keep those that decode to a valid FRST. Do not replace infeasible proposals. If none remain, continue with the next parent.
3. Evaluate each feasible neighbor once in the original randomized proposal order until the pool or budget is exhausted. Count each evaluation when it occurs, including candidates that will never enter the queue. Update the incumbent and record the search curve immediately, even at checkpoints inside a pool. Never use a later evaluation to revise an earlier checkpoint.
4. Use the same utility direction as the benchmark. Maximize log volume, log axion decay constant or negative Mori ray count. Rank by the measured values, with the existing seeded tie breaks. Reuse `select_face_stratified` with `face_cap=1`. Each pass takes at most one remaining edit from each face in descending score order. If there are more faces than slots, take the highest-scoring representatives. If fewer, continue with the second-ranked edits, then the third-ranked edits, until 16 slots are filled or no candidates remain. When at most 16 candidates are available, retain all in score order.
5. Insert only those retained into the same best-first queue using their stored utilities. No second evaluation is needed. End at the query limit or an empty queue. Report the best value among the initial state and **all** evaluated neighbors. Use the existing per-task query budgets, with elapsed time and expansion counts reported separately.

### Check on a recorded pool

The first volume expansion on h = 35, polytope 0, start 0, search seed 0 has 128 proposals, 94 feasible neighbors and 12 represented faces. The recorded Face Quota batch takes 12 first choices and four second choices. For that pool with at least 94 queries left, Exact Score would spend 94 queries and enqueue 16 neighbors with the same 12 + 4 allocation. The identities can differ. With ten queries left it would evaluate only ten neighbors. This is a budget example, not a measured Exact Score search result.

On a completed pool the highest-utility candidate is always retained. Selection affects subsequent expansions. An equal-query comparison tests the cost of screening the pool using measured objectives, and does not imply an upper bound on the performance of a learned search.
