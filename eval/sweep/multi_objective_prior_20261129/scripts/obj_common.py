"""Shared runtime guards, persistence launcher, objective registry, and ranking metrics."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
STUDY_DIR = REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129"
PYTHON_BIN = "/home/yiranwang/anaconda3/envs/sage/bin/python"
SOCKET0_CPUS = "0-21,44-65"
ALLOWED_GPUS = (0, 1, 2)
MIN_RAM_FREE_GB = 32.0
WANDB_PROJECT = "calabi_yau_multi_objective_prior"


OBJECTIVE_SPECS = {
    "min_mori_cap": {
        "name": "min_mori_cap",
        "goal": "min",
        "mori_cap_backend": "mosek",
        "raw_to_utility": lambda v: -float(v),
        "utility_to_raw": lambda u: -float(u),
        "utility_label": "-mori_rays",
        "raw_label": "mori_rays",
    },
    "max_lightest_axion_f": {
        "name": "max_lightest_axion_f",
        "goal": "max",
        "mori_cap_backend": None,
        "raw_to_utility": lambda v: float(v),
        "utility_to_raw": lambda u: float(u),
        "utility_label": "ln(f/Mpl)",
        "raw_label": "ln(f/Mpl)",
    },
    "max_lightest_axion_wgc": {
        "name": "max_lightest_axion_wgc",
        "goal": "max",
        "mori_cap_backend": None,
        "raw_to_utility": lambda v: float(v),
        "utility_to_raw": lambda u: float(u),
        "utility_label": "ln(fS/Mpl)",
        "raw_label": "ln(fS/Mpl)",
    },
    "max_wgc_max_sf": {
        "name": "max_wgc_max_sf",
        "goal": "max",
        "mori_cap_backend": None,
        "raw_to_utility": lambda v: float(v),
        "utility_to_raw": lambda u: float(u),
        "utility_label": "max_ln(fS/Mpl)",
        "raw_label": "max_ln(fS/Mpl)",
    },
    "max_wgc_spectral": {
        "name": "max_wgc_spectral",
        "goal": "max",
        "mori_cap_backend": None,
        "raw_to_utility": lambda v: float(v),
        "utility_to_raw": lambda u: float(u),
        "utility_label": "-ln(sigma_min(Z))",
        "raw_label": "-ln(sigma_min(Z))",
    },
    "max_kcup": {
        "name": "max_kcup",
        "goal": "max",
        "mori_cap_backend": None,
        "raw_to_utility": lambda v: math.log(float(v)),
        "utility_to_raw": lambda u: math.exp(float(u)),
        "utility_label": "lnV",
        "raw_label": "V",
    },
}


def get_objective_spec(objective: str) -> dict:
    if objective not in OBJECTIVE_SPECS:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {tuple(OBJECTIVE_SPECS)}.")
    return OBJECTIVE_SPECS[objective]


def make_reward_and_objective(objective: str):
    from reward_functions import get_objective, get_reward

    spec = get_objective_spec(objective)
    kwargs = {}
    if spec["mori_cap_backend"] is not None:
        kwargs["mori_cap_backend"] = spec["mori_cap_backend"]
    reward = get_reward(objective, **kwargs)
    obj_fn = get_objective(objective, reward=reward)
    return reward, obj_fn, spec


def dataset_path_for(split: str, h11: int) -> Path:
    if split == "train":
        if h11 in (15, 20):
            return REPO_ROOT / "data" / "cy" / "favorable_v1" / "train" / f"h11_{h11}.samples.jsonl"
        if h11 in (25, 30):
            return REPO_ROOT / "data" / "cy" / "favorable_25_30_v1" / "train" / f"h11_{h11}.samples.jsonl"
        if h11 in (35, 40, 45, 50):
            return REPO_ROOT / "data" / "cy" / "favorable_large_v1" / "train" / f"h11_{h11}.samples.jsonl"
    elif split == "dev":
        if h11 in (15, 20):
            return REPO_ROOT / "data" / "cy" / "favorable_v1" / "dev" / f"h11_{h11}.samples.jsonl"
        if h11 in (25, 30):
            return REPO_ROOT / "data" / "cy" / "favorable_25_30_v1" / "dev" / f"h11_{h11}.samples.jsonl"
    elif split == "test":
        if h11 in (25, 30):
            return REPO_ROOT / "data" / "cy" / "favorable_v1" / "test" / f"h11_{h11}.samples.jsonl"
    raise ValueError(f"No dataset path configured for split={split!r}, h11={h11}.")


def host_available_ram_gb() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    raise RuntimeError("Could not read MemAvailable from /proc/meminfo.")


def check_ram_cushion(min_free_gb: float = MIN_RAM_FREE_GB, *, label: str = "") -> float:
    avail = host_available_ram_gb()
    if avail < min_free_gb:
        raise MemoryError(
            f"Host MemAvailable {avail:.2f} GiB < required {min_free_gb:.2f} GiB cushion ({label})."
        )
    return avail


def wait_for_ram_cushion(
    min_free_gb: float = 36.0,
    *,
    hard_abort_gb: float = MIN_RAM_FREE_GB,
    max_wait_sec: float = 1800.0,
    label: str = "",
) -> float:
    """Wait politely when external host jobs dip MemAvailable between hard_abort_gb and min_free_gb."""
    waited = 0.0
    while True:
        avail = host_available_ram_gb()
        if avail < hard_abort_gb:
            raise MemoryError(
                f"Host MemAvailable {avail:.2f} GiB < hard floor {hard_abort_gb:.2f} GiB ({label})."
            )
        if avail >= min_free_gb:
            return avail
        if waited >= max_wait_sec:
            raise MemoryError(
                f"Host MemAvailable stayed below {min_free_gb:.2f} GiB for {max_wait_sec:.0f}s "
                f"(now {avail:.2f} GiB, {label})."
            )
        print(
            f"[RAM WAIT] MemAvailable={avail:.2f} GiB (< {min_free_gb:.1f} GiB, >= {hard_abort_gb:.1f} GiB); "
            f"sleeping 15s ({label})",
            flush=True,
        )
        time.sleep(15.0)
        waited += 15.0


def base_env(*, gpu_index: int | str | None = None, wandb_mode: str = "online") -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(REPO_ROOT),
        "MOSEKLM_LICENSE_FILE": "/home/yiranwang/mosek/mosek.lic",
        "CYTOOLS_REGULARITY_BACKEND": "mosek",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "WANDB_MODE": wandb_mode,
        "WANDB_DIR": str(STUDY_DIR / "wandb"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    return env


def launch_persistent(name: str, cmd: str, log_path: str | Path, *, gpu_index: int | str | None = None) -> int:
    """Launch a command double-forked via setsid nohup pinned to Socket 0 CPUs and log PID."""
    check_ram_cushion(34.0, label=f"before launch {name}")
    (STUDY_DIR / "logs").mkdir(parents=True, exist_ok=True)
    (STUDY_DIR / "wandb").mkdir(parents=True, exist_ok=True)
    log_p = Path(log_path)
    log_p.parent.mkdir(parents=True, exist_ok=True)
    full_cmd = f"cd {REPO_ROOT} && {cmd}"
    env = base_env(gpu_index=gpu_index)
    wrapper = f'setsid nohup taskset -c {SOCKET0_CPUS} bash -c {json.dumps(full_cmd)} < /dev/null >> {json.dumps(str(log_p))} 2>&1 & echo $!'
    out = subprocess.check_output(["bash", "-c", wrapper], env=env, text=True).strip()
    pid = int(out.splitlines()[-1])
    record = {
        "name": name,
        "pid": pid,
        "cmd": full_cmd,
        "gpu_index": gpu_index,
        "log": str(log_p),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with (STUDY_DIR / "logs" / "pids.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return pid


def expected_max_random(sorted_values: np.ndarray, k: int) -> float:
    n = len(sorted_values)
    if k <= 0 or n == 0:
        return 0.0
    if k >= n:
        return float(sorted_values[-1])
    total = math.comb(n, k)
    return sum(float(sorted_values[j]) * math.comb(j, k - 1) for j in range(k - 1, n)) / total


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = int(labels.sum())
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def group_right_tail_metrics(
    scores: np.ndarray,
    feas: np.ndarray,
    du: np.ndarray,
    symdiff: np.ndarray,
    rng: np.random.Generator,
    *,
    k_budget: int = 16,
    feas_scores: np.ndarray | None = None,
    tie_draws: int = 64,
) -> dict[str, float]:
    """Aligned right-tail ranking metrics for one expansion group using unified utility delta `du`."""
    f_idx = np.where(feas)[0]
    n_all, n_f = len(feas), len(f_idx)
    values = du[f_idx]
    sf = scores[f_idx]
    sds = symdiff[f_idx]
    k = min(n_f, max(1, int(math.floor(k_budget * n_f / max(n_all, 1) + 0.5))))
    erand = expected_max_random(np.sort(values), k)
    best_val = float(values.max())
    has_pos = bool((values > 0.0).any())

    rho = float(spearmanr(sf, values).correlation) if np.ptp(sf) > 0 and np.ptp(values) > 0 else float("nan")
    has_ties = len(np.unique(sf)) < n_f
    reps = tie_draws if has_ties else 1
    topks, recalls_top1, recalls_at_k, pos_hits, sd_p50s, sd_p90s = [], [], [], [], [], []
    for _ in range(reps):
        order = np.lexsort((rng.random(n_f), -sf))
        chosen = order[:k]
        chosen_vals = values[chosen]
        chosen_sds = sds[chosen]
        topks.append(float(chosen_vals.max()))
        recalls_top1.append(float(values[order[0]] >= best_val - 1e-12))
        recalls_at_k.append(float(chosen_vals.max() >= best_val - 1e-12))
        if has_pos:
            pos_hits.append(float((chosen_vals > 0.0).any()))
        sd_p50s.append(float(np.median(chosen_sds)))
        sd_p90s.append(float(np.percentile(chosen_sds, 90)))

    out = {
        "F": float(n_f),
        "N": float(n_all),
        "k": float(k),
        "erand": float(erand),
        "spearman_u": rho,
        "recall_top1": float(np.mean(recalls_top1)),
        "top1_recall_at_k": float(np.mean(recalls_at_k)),
        "topk_max_du": float(np.mean(topks)),
        "topk_max_du_gain": float(np.mean(topks) - erand),
        "pos_hit_at_k": float(np.mean(pos_hits)) if has_pos else float("nan"),
        "selected_symdiff_p50": float(np.mean(sd_p50s)),
        "selected_symdiff_p90": float(np.mean(sd_p90s)),
        "auc_score": compute_auc(scores, feas),
    }
    if feas_scores is not None:
        out["feas_auc"] = compute_auc(feas_scores, feas)
    return out


def cluster_bootstrap_summary(
    per_group: list[dict[str, float]],
    poly_ids: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Aggregate group metrics with 95% polytope-level cluster bootstrap confidence intervals."""
    rng = np.random.default_rng(seed)
    unique_polys = sorted(set(poly_ids))
    poly_arr = np.asarray(poly_ids, dtype=np.int64)
    by_poly_idx = [np.nonzero(poly_arr == p)[0] for p in unique_polys]
    n_p = len(unique_polys)
    boot_draws = rng.integers(0, n_p, size=(n_boot, n_p))

    keys = [
        "spearman_u", "topk_max_du_gain", "topk_max_du",
        "pos_hit_at_k", "top1_recall_at_k", "recall_top1",
        "selected_symdiff_p50", "selected_symdiff_p90", "auc_score",
    ]
    if any("feas_auc" in g for g in per_group):
        keys.append("feas_auc")

    summary = {"n_groups": len(per_group), "n_polytopes": n_p}
    for key in keys:
        vals = np.array([g.get(key, float("nan")) for g in per_group], dtype=np.float64)
        valid_mask = np.isfinite(vals)
        if not valid_mask.any():
            continue
        point = float(np.nanmean(vals))
        poly_sums = np.array([np.nansum(vals[idx]) for idx in by_poly_idx], dtype=np.float64)
        poly_cnts = np.array([np.sum(np.isfinite(vals[idx])) for idx in by_poly_idx], dtype=np.float64)
        boot_means = []
        for row in boot_draws:
            c = poly_cnts[row].sum()
            if c > 0:
                boot_means.append(poly_sums[row].sum() / c)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        summary[key] = {"mean": point, "ci_low": float(lo), "ci_high": float(hi)}
    return summary


def _bootstrap_poly_values(values: list[float], *, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    point = float(arr.mean())
    if len(arr) == 1:
        return {"mean": point, "ci_low": point, "ci_high": point, "n": 1}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[draws].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(arr))}


def eval_polytope_global_and_breakthrough(
    scores_by_poly: dict[int, np.ndarray] | None,
    feas_scores_by_poly: dict[int, np.ndarray] | None,
    caches: dict[int, dict],
    poly_list: list[int],
    *,
    local_scores_by_group: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] | None = None,
    seed: int = 0,
    n_pools: int = 100,
    n_boot: int = 2000,
) -> dict:
    """Evaluate global within-polytope ranking + dimensionless breakthrough (du > 0.5*poly_std) hit@25%."""
    rng = np.random.default_rng(seed)
    g_rhos, g_top20_rhos, g_gains = [], [], []
    g_rho_polys, g_gain_polys = [], []
    bt_half_std_vals, bt_half_std_pids = [], []
    bt_pos_vals, bt_pos_pids = [], []
    top25_vals, top25_pids = [], []
    feas_aucs, feas_pids = [], []

    for p in poly_list:
        c = caches[p]
        pids = np.asarray(c["pool_ids"], dtype=np.int64)
        pool_u = np.asarray(c["pool_utility"] if "pool_utility" in c else c["pool_lnV"], dtype=np.float64)
        poly_std = max(float(np.std(pool_u)) if len(pool_u) >= 2 else 1.0, 1e-6)

        if scores_by_poly is not None and p in scores_by_poly and len(pids) >= 8:
            sc_all = scores_by_poly[p]
            s_p = np.asarray(sc_all[pids], dtype=np.float64)
            if np.ptp(s_p) > 0 and np.ptp(pool_u) > 0:
                g_rhos.append(float(spearmanr(s_p, pool_u).correlation))
                g_rho_polys.append(int(p))
                top20_mask = pool_u >= np.percentile(pool_u, 80)
                if top20_mask.sum() >= 5 and np.ptp(s_p[top20_mask]) > 0 and np.ptp(pool_u[top20_mask]) > 0:
                    g_top20_rhos.append(float(spearmanr(s_p[top20_mask], pool_u[top20_mask]).correlation))
            pool_k = min(128, len(pids))
            pick_k = min(16, pool_k)
            gains_p = []
            for _ in range(n_pools):
                idx = rng.choice(len(pids), size=pool_k, replace=False)
                y = pool_u[idx]
                sm = s_p[idx]
                order = np.lexsort((rng.random(pool_k), -sm))
                top_mod = float(y[order[:pick_k]].max())
                erand = expected_max_random(np.sort(y), pick_k)
                gains_p.append(top_mod - erand)
            g_gains.append(float(np.mean(gains_p)))
            g_gain_polys.append(int(p))

        for gidx, g in enumerate(c["groups"]):
            feas = np.asarray(g["feasible"], dtype=bool)
            n_f = int(feas.sum())
            if n_f < 2:
                continue
            du_raw = g["delta_utility"] if "delta_utility" in g else g["dlnV"]
            dus = np.asarray(du_raw[feas], dtype=np.float64)
            if not np.isfinite(dus).all():
                continue
            if scores_by_poly is not None and p in scores_by_poly:
                cids = np.asarray(g["child_ids"], dtype=np.int64)
                sc_all_g = np.asarray(scores_by_poly[p][cids], dtype=np.float64)
                fe_all_g = (
                    np.asarray(feas_scores_by_poly[p][cids], dtype=np.float64)
                    if (feas_scores_by_poly is not None and p in feas_scores_by_poly and feas_scores_by_poly[p] is not None)
                    else None
                )
            elif local_scores_by_group is not None and (p, gidx) in local_scores_by_group:
                sc_raw, fe_raw = local_scores_by_group[(p, gidx)]
                sc_all_g = np.asarray(sc_raw, dtype=np.float64)
                fe_all_g = np.asarray(fe_raw, dtype=np.float64) if fe_raw is not None else None
            else:
                continue

            if fe_all_g is not None and feas.sum() > 0 and (~feas).sum() > 0:
                feas_aucs.append(compute_auc(fe_all_g, feas))
                feas_pids.append(p)

            sc_f = sc_all_g[feas]
            k_tight = max(1, n_f // 4)
            order = np.lexsort((rng.random(n_f), -sc_f))
            chosen = order[:k_tight]
            chosen_dus = dus[chosen]

            erand = expected_max_random(np.sort(dus), k_tight)
            top25_vals.append({"val": float(chosen_dus.max() - erand)})
            top25_pids.append(p)
            bt_thresh = 0.5 * poly_std
            if (dus > bt_thresh).any():
                bt_half_std_vals.append({"val": float((chosen_dus > bt_thresh).any())})
                bt_half_std_pids.append(p)
            if (dus > 0.0).any():
                bt_pos_vals.append({"val": float((chosen_dus > 0.0).any())})
                bt_pos_pids.append(p)

    def _cluster_val(rows, pids_l, bseed):
        if not rows:
            return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
        arr = np.array([r["val"] for r in rows], dtype=np.float64)
        uniq = sorted(set(pids_l))
        p_arr = np.asarray(pids_l, dtype=np.int64)
        idx_by_p = [np.nonzero(p_arr == q)[0] for q in uniq]
        sums = np.array([arr[idx].sum() for idx in idx_by_p], dtype=np.float64)
        cnts = np.array([len(idx) for idx in idx_by_p], dtype=np.float64)
        point = float(arr.mean())
        if len(uniq) == 1:
            return {"mean": point, "ci_low": point, "ci_high": point, "n": int(len(arr))}
        brng = np.random.default_rng(bseed)
        draws = brng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        bmeans = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1.0)
        lo, hi = np.percentile(bmeans, [2.5, 97.5])
        return {"mean": point, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(arr))}

    out = {
        "bt_half_std_hit_at_25pct": _cluster_val(bt_half_std_vals, bt_half_std_pids, seed + 1),
        "bt_pos_hit_at_25pct": _cluster_val(bt_pos_vals, bt_pos_pids, seed + 2),
        "local_top25pct_gain": _cluster_val(top25_vals, top25_pids, seed + 3),
    }
    if g_rhos:
        out["global_spearman"] = _bootstrap_poly_values(g_rhos, n_boot=n_boot, seed=seed + 4)
        out["global_top20_spearman"] = _bootstrap_poly_values(g_top20_rhos, n_boot=n_boot, seed=seed + 5)
        out["per_poly_global_spearman"] = {int(p): float(r) for p, r in zip(g_rho_polys, g_rhos)}
    if g_gains:
        out["global_128_to_16_gain"] = _bootstrap_poly_values(g_gains, n_boot=n_boot, seed=seed + 6)
        out["per_poly_global_gain"] = {int(p): float(g) for p, g in zip(g_gain_polys, g_gains)}
    if feas_aucs:
        out["feas_auc_global"] = _cluster_val([{"val": x} for x in feas_aucs], feas_pids, seed + 7)
    return out
