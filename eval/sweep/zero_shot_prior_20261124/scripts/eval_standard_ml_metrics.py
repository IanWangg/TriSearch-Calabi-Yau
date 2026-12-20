"""Compute standard textbook ML ranking & calibration metrics across all encoder, loss, and ranker variants:
- Spearman's rank correlation rho (polytope-level)
- NDCG@16 (Normalized Discounted Cumulative Gain on parent expansion pools & 128-state pools)
- Hit@25% (Top-1 Best-Candidate Recall within top 25% of each improving parent expansion pool)
- Raw Value Prediction RMSE & Bias across h11={20,25,30} -> h11=50 (for Value Regression vs Ranking diagnostic)
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import STUDY_DIR  # noqa: E402
from core.two_face_geometry_v2 import collate_v2_states  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config, extract_tabular_v2_features  # noqa: E402

H11_VALUES = (20, 25, 30)


def _cluster_boot(vals: list[float], pids: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    p_arr = np.asarray(pids, dtype=np.int64)
    uniq = sorted(set(pids))
    mean = float(arr.mean())
    if len(uniq) <= 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": len(vals)}
    idx_by_p = [np.nonzero(p_arr == q)[0] for q in uniq]
    sums = np.array([arr[ix].sum() for ix in idx_by_p], dtype=np.float64)
    cnts = np.array([len(ix) for ix in idx_by_p], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    bmeans = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1.0)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {"mean": mean, "ci_low": float(lo), "ci_high": float(hi), "n": len(vals)}


def _ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int) -> float:
    m = min(int(k), len(scores))
    if m <= 0 or float(np.max(rel)) <= 1e-12:
        return float("nan")
    discounts = 1.0 / np.log2(np.arange(2, m + 2, dtype=np.float64))
    pred_order = np.argsort(-scores, kind="mergesort")[:m]
    ideal_order = np.argsort(-rel, kind="mergesort")[:m]
    dcg = float(np.sum(rel[pred_order] * discounts))
    idcg = float(np.sum(rel[ideal_order] * discounts))
    return dcg / idcg if idcg > 1e-12 else float("nan")


def compute_poly_standard_metrics(
    scores_by_poly: dict[int, np.ndarray] | None,
    caches: dict[int, dict],
    poly_list: list[int],
    *,
    local_scores_by_group: dict[tuple[int, int], np.ndarray] | None = None,
    seed: int = 0,
    hits_by_group: dict[tuple[int, int], float] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)

    rho_rows, rho_pids = [], []
    ndcg_local_rows, ndcg_local_pids = [], []
    hit25_rows, hit25_pids = [], []
    ndcg_g128_rows, ndcg_g128_pids = [], []

    for p in poly_list:
        c = caches[p]
        sc_all = scores_by_poly[p] if scores_by_poly is not None else None

        if sc_all is not None and len(c["pool_ids"]) >= 10:
            pids_u = c["pool_ids"]
            y_u = np.asarray(c["pool_lnV"], dtype=np.float64)
            s_u = np.asarray(sc_all[pids_u], dtype=np.float64)
            rho = float(spearmanr(s_u, y_u).statistic)
            if np.isfinite(rho):
                rho_rows.append({"spearman": rho})
                rho_pids.append(p)

            # Polytope 128-candidate NDCG@16
            n_u = len(y_u)
            if n_u >= 20:
                p_ndcgs = []
                for _ in range(50):
                    idx = rng.choice(n_u, size=min(128, n_u), replace=False) if n_u > 128 else np.arange(n_u)
                    sub_y = y_u[idx]
                    rel = np.maximum(0.0, sub_y - float(np.min(sub_y)))
                    val = _ndcg_at_k(s_u[idx], rel, 16)
                    if np.isfinite(val):
                        p_ndcgs.append(val)
                if p_ndcgs:
                    ndcg_g128_rows.append({"ndcg16_global": float(np.mean(p_ndcgs))})
                    ndcg_g128_pids.append(p)

        for gidx, g in enumerate(c["groups"]):
            feas = g["feasible"]
            if int(feas.sum()) < 4:
                continue
            dlnv = np.asarray(g["dlnV"][feas], dtype=np.float64)
            lnv = np.asarray(g["lnV"][feas], dtype=np.float64)
            if local_scores_by_group is not None:
                if (p, gidx) not in local_scores_by_group:
                    continue
                sc = np.asarray(local_scores_by_group[(p, gidx)][feas], dtype=np.float64)
            else:
                sc = np.asarray(sc_all[g["child_ids"][feas]], dtype=np.float64)
            # Break ties randomly for fair uniform baseline evaluation
            sc_noisy = sc + rng.uniform(-1e-11, 1e-11, size=len(sc))

            rel_pos = np.maximum(0.0, dlnv)
            if float(np.max(rel_pos)) > 1e-6:
                nd = _ndcg_at_k(sc_noisy, rel_pos, min(16, max(1, len(sc) // 4)))
                if np.isfinite(nd):
                    ndcg_local_rows.append({"ndcg_pool": nd})
                    ndcg_local_pids.append(p)

                if len(sc) >= 8:
                    k25 = max(1, len(sc) // 4)
                    top_idx = set(np.argsort(-sc_noisy)[:k25].tolist())
                    best_true = float(np.max(lnv))
                    opt_set = set(np.nonzero(lnv >= best_true - 1e-9)[0].tolist())
                    hit = 1.0 if (top_idx & opt_set) else 0.0
                    hit25_rows.append({"hit25_opt": hit})
                    hit25_pids.append(p)
                    if hits_by_group is not None:
                        hits_by_group[p, gidx] = hit

    out = {}
    if rho_rows:
        out["spearman"] = _cluster_boot([r["spearman"] for r in rho_rows], rho_pids, n_boot=2000, seed=seed)
    if ndcg_g128_rows:
        out["ndcg16_global"] = _cluster_boot([r["ndcg16_global"] for r in ndcg_g128_rows], ndcg_g128_pids, n_boot=2000, seed=seed)
    if ndcg_local_rows:
        out["ndcg_pool"] = _cluster_boot([r["ndcg_pool"] for r in ndcg_local_rows], ndcg_local_pids, n_boot=2000, seed=seed)
    if hit25_rows:
        out["hit25_opt"] = _cluster_boot([r["hit25_opt"] for r in hit25_rows], hit25_pids, n_boot=2000, seed=seed)
    return out


def score_ckpts(ckpts: list[Path], caches: dict[int, dict], static_by_poly: dict | None, polys: list[int],
                device: torch.device, *, standardize_ens: bool = True,
                member_scores: dict[int, list[np.ndarray]] | None = None):
    models = []
    for cp in ckpts:
        payload = torch.load(cp, map_location=device, weights_only=False)
        mdl = build_surrogate_from_config(payload["config"], device=device)
        mdl.load_state_dict(payload["model"])
        mdl.eval()
        models.append(mdl)
    out_sc = {}
    raw_sc = {}
    with torch.no_grad():
        for p in polys:
            states = caches[p]["states"]
            per_m = [[] for _ in models]
            for start in range(0, len(states), 256):
                batch = collate_v2_states(states[start : start + 256], static_by_poly=static_by_poly).to(device)
                for mi, mdl in enumerate(models):
                    sc, _, _ = mdl(batch)
                    per_m[mi].append(sc.double().cpu().numpy())
            cat_m = [np.concatenate(x) for x in per_m]
            if member_scores is not None:
                member_scores[p] = cat_m
            raw_sc[p] = np.mean(cat_m, axis=0)
            if standardize_ens and len(models) > 1:
                norm_m = [(s - s.mean()) / (s.std() + 1e-8) if s.std() > 1e-8 else (s - s.mean()) for s in cat_m]
                out_sc[p] = np.mean(norm_m, axis=0)
            else:
                out_sc[p] = raw_sc[p]
    return out_sc, raw_sc


def main() -> None:
    device = torch.device("cuda:7" if torch.cuda.is_available() else "cpu")
    cache_dir = STUDY_DIR / "cache" / "r2_states"
    dv_caches, dv_static, dv_by_h11 = {}, {}, {}
    for h11 in H11_VALUES:
        pl = torch.load(cache_dir / f"dev_h11_{h11}.pt", map_location="cpu", weights_only=False)
        dv_static.update(pl["static_by_poly"])
        dv_by_h11[h11] = sorted(pl["poly_data"].keys())
        dv_caches.update(pl["poly_data"])
    all_dev_polys = [p for h in H11_VALUES for p in dv_by_h11[h]]

    h50_dir = STUDY_DIR / "cache" / "h11_50_states"
    h50_caches = {p: torch.load(h50_dir / f"poly{p}.pt", map_location="cpu", weights_only=False) for p in range(10)}
    h50_polys = list(range(10))

    results = {"dev": {}, "h50_zeroshot": {}, "h50_cv5": {}, "value_calibration": {}}

    # 1. Random & Symdiff baselines
    rng = np.random.default_rng(0)
    results["dev"]["random"] = compute_poly_standard_metrics(
        {p: rng.random(len(dv_caches[p]["states"])) for p in all_dev_polys}, dv_caches, all_dev_polys, seed=0
    )
    results["h50_zeroshot"]["random"] = compute_poly_standard_metrics(
        {p: rng.random(len(h50_caches[p]["states"])) for p in h50_polys}, h50_caches, h50_polys, seed=50
    )
    sd_dev = {(p, gi): -g["symdiff"] for p in all_dev_polys for gi, g in enumerate(dv_caches[p]["groups"])}
    sd_50 = {(p, gi): -g["symdiff"] for p in h50_polys for gi, g in enumerate(h50_caches[p]["groups"])}
    results["dev"]["smaller_symdiff"] = compute_poly_standard_metrics(None, dv_caches, all_dev_polys, local_scores_by_group=sd_dev, seed=0)
    results["h50_zeroshot"]["smaller_symdiff"] = compute_poly_standard_metrics(None, h50_caches, h50_polys, local_scores_by_group=sd_50, seed=50)

    # 2. GBDT Ens3 on r2_states
    tr_X, tr_y = [], []
    for h11 in H11_VALUES:
        pl = torch.load(cache_dir / f"train_h11_{h11}.pt", map_location="cpu", weights_only=False)
        st_s = pl["static_by_poly"]
        for p, c in pl["poly_data"].items():
            pids_u = c["pool_ids"]
            y_u = np.asarray(c["pool_lnV"], dtype=np.float32)
            if len(pids_u) < 2:
                continue
            y_std = (y_u - y_u.mean()) / max(float(y_u.std()), 0.5)
            states = [c["states"][int(i)] for i in pids_u]
            xs = []
            with torch.no_grad():
                for start in range(0, len(states), 512):
                    b = collate_v2_states(states[start : start + 512], static_by_poly=st_s).to(device)
                    xs.append(extract_tabular_v2_features(b).cpu().numpy())
            tr_X.append(np.concatenate(xs, axis=0))
            tr_y.append(y_std)
        del pl
        gc.collect()
    X_all = np.concatenate(tr_X, axis=0)
    y_all = np.concatenate(tr_y, axis=0)
    gbdts = []
    for s in range(3):
        m = HistGradientBoostingRegressor(max_iter=400, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=100 + s)
        m.fit(X_all, y_all)
        gbdts.append(m)

    def score_gbdt(caches_d, static_d, plist):
        out_s = {}
        for p in plist:
            states = caches_d[p]["states"]
            xs = []
            with torch.no_grad():
                for start in range(0, len(states), 512):
                    b = collate_v2_states(states[start : start + 512], static_by_poly=static_d).to(device)
                    xs.append(extract_tabular_v2_features(b).cpu().numpy())
            Xp = np.concatenate(xs, axis=0)
            preds = [(m.predict(Xp) - np.mean(m.predict(Xp))) / (np.std(m.predict(Xp)) + 1e-8) for m in gbdts]
            out_s[p] = np.mean(preds, axis=0)
        return out_s

    results["dev"]["gbdt_ens3"] = compute_poly_standard_metrics(score_gbdt(dv_caches, dv_static, all_dev_polys), dv_caches, all_dev_polys, seed=0)
    results["h50_zeroshot"]["gbdt_ens3"] = compute_poly_standard_metrics(score_gbdt(h50_caches, None, h50_polys), h50_caches, h50_polys, seed=50)

    # 3. Checkpoint-based models (Loss ablations + Architecture/Ranker ablations)
    ckpt_root = STUDY_DIR / "checkpoints"
    model_specs = [
        ("v2_raw_mse_s0", [ckpt_root / "review_ablations" / "r2_v2_raw_mse_s0.pt"]),
        ("v2_raw_mse_ens3", [ckpt_root / "review_ablations" / f"r2_v2_raw_mse_s{i}.pt" for i in range(3)]),
        ("v2_std_mse_s0", [ckpt_root / "review_ablations" / "r2_v2_std_mse_s0.pt"]),
        ("v2_pair_unif_s0", [ckpt_root / "review_ablations" / "r2_v2_pair_unif_s0.pt"]),
        ("v2_pair_top_s0", [ckpt_root / "phase4" / "r2_v2_s0.pt"]),
        ("v1_r1_s0", [ckpt_root / "phase2" / "r1_v1_s0.pt"]),
        ("tabular_mlp_ens3", [ckpt_root / "review_ablations" / f"r2_mlp_s{i}.pt" for i in range(3)]),
        ("v2_r1_ens3", [ckpt_root / "phase2" / f"r1_v2_s{i}.pt" for i in range(3)]),
        ("v2_r2_ens3", [ckpt_root / "phase4" / f"r2_v2_s{i}.pt" for i in range(3)]),
    ]
    for name, paths in model_specs:
        if not all(p.exists() for p in paths):
            print(f"[SKIP missing] {name}")
            continue
        sc_dv, raw_dv = score_ckpts(paths, dv_caches, dv_static, all_dev_polys, device)
        sc_50, raw_50 = score_ckpts(paths, h50_caches, None, h50_polys, device)
        results["dev"][name] = compute_poly_standard_metrics(sc_dv, dv_caches, all_dev_polys, seed=0)
        results["h50_zeroshot"][name] = compute_poly_standard_metrics(sc_50, h50_caches, h50_polys, seed=50)

        if name == "v2_raw_mse_ens3":
            # Record raw predicted y_hat vs true lnV across scales for Value-vs-Ranking calibration plot!
            cal = {}
            for h11 in H11_VALUES:
                yt, yp = [], []
                for p in dv_by_h11[h11]:
                    pids_u = dv_caches[p]["pool_ids"]
                    yt.extend(np.asarray(dv_caches[p]["pool_lnV"], dtype=float).tolist())
                    yp.extend(np.asarray(raw_dv[p][pids_u], dtype=float).tolist())
                yt_a, yp_a = np.asarray(yt), np.asarray(yp)
                cal[f"h{h11}"] = {
                    "rmse": float(np.sqrt(np.mean((yp_a - yt_a) ** 2))),
                    "bias": float(np.mean(yp_a - yt_a)),
                    "yt_sample": yt_a[:: max(1, len(yt_a) // 250)].tolist(),
                    "yp_sample": yp_a[:: max(1, len(yp_a) // 250)].tolist(),
                }
            yt50, yp50 = [], []
            for p in h50_polys:
                pids_u = h50_caches[p]["pool_ids"]
                yt50.extend(np.asarray(h50_caches[p]["pool_lnV"], dtype=float).tolist())
                yp50.extend(np.asarray(raw_50[p][pids_u], dtype=float).tolist())
            yt50_a, yp50_a = np.asarray(yt50), np.asarray(yp50)
            cal["h50"] = {
                "rmse": float(np.sqrt(np.mean((yp50_a - yt50_a) ** 2))),
                "bias": float(np.mean(yp50_a - yt50_a)),
                "yt_sample": yt50_a[:: max(1, len(yt50_a) // 350)].tolist(),
                "yp_sample": yp50_a[:: max(1, len(yp50_a) // 350)].tolist(),
            }
            results["value_calibration"] = cal

    # 4. 5-fold CV on h11=50 from saved phase1 checkpoints (folds: fold i tests polys [2*i, 2*i+1])
    for cv_var in ["v1_pairwise_dv", "v2_circuits_only", "v2_circuits_pd"]:
        sc_cv = {}
        ok_all = True
        for fold in range(5):
            cp = ckpt_root / "phase1" / f"{cv_var}_f{fold}_s0.pt"
            if not cp.exists():
                ok_all = False
                break
            t_polys = [2 * fold, 2 * fold + 1]
            sc_f, _ = score_ckpts([cp], h50_caches, None, t_polys, device)
            sc_cv.update(sc_f)
        if ok_all:
            results["h50_cv5"][cv_var] = compute_poly_standard_metrics(sc_cv, h50_caches, h50_polys, seed=50)

    out_path = STUDY_DIR / "results" / "review_ablations" / "standard_ml_metrics.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[SAVED] {out_path}")

    for split_name in ("dev", "h50_cv5", "h50_zeroshot"):
        print(f"\n=== {split_name} ===")
        for mname, d in results[split_name].items():
            sp = d.get("spearman", {}).get("mean", float("nan"))
            ng = d.get("ndcg16_global", {}).get("mean", float("nan"))
            nl = d.get("ndcg_pool", {}).get("mean", float("nan"))
            ht = d.get("hit25_opt", {}).get("mean", float("nan"))
            print(f"  {mname:20s}: Spearman={sp:+.3f}  NDCG@16(global)={ng:.3f}  NDCG@k(pool)={nl:.3f}  Hit@25%(opt)={ht:.3f}")


if __name__ == "__main__":
    main()
