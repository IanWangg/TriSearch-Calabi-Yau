"""Compute single-model (s0) offline h=50 loss ablation, MSE calibration, and h=35 quota pool snapshot."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.stats import spearmanr
import torch

REPO = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval/sweep/zero_shot_prior_20261124/scripts"))

from core.canonical_two_face_geometry import collate_canonical_states  # noqa: E402
from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, select_face_stratified  # noqa: E402
from eval_standard_ml_metrics import _ndcg_at_k  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402

STUDY = REPO / "eval/sweep/canonical_pairformer_20261222"
OUT_DIR = STUDY / "results/single_model_v1/paper_artifacts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _mean_se(xs: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "stderr": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def _score_h50_cache(ckpt: Path, device: torch.device, batch_size: int = 64) -> tuple[dict[int, dict], dict[int, np.ndarray]]:
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    mdl = build_surrogate_from_config(payload["config"], device=device)
    mdl.load_state_dict(payload["model"])
    mdl.eval()

    caches: dict[int, dict] = {}
    scores: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for p in range(10):
            pc = torch.load(STUDY / f"cache/h11_50_v3/poly{p}.pt", map_location="cpu", weights_only=False)
            caches[p] = pc
            st_map = {p: pc["static"]}
            states = pc["states"]
            chunks = []
            for start in range(0, len(states), batch_size):
                batch = collate_canonical_states(states[start : start + batch_size], static_by_poly=st_map).to(device)
                sc, _, _ = mdl(batch)
                chunks.append(sc.double().cpu().numpy())
            scores[p] = np.concatenate(chunks)
    return caches, scores


def _eval_offline_exact_se(scores_by_poly: dict[int, np.ndarray] | None, caches: dict[int, dict], seed: int = 50) -> dict:
    rng = np.random.default_rng(seed)
    rho_polys = []
    ndcg_all, ndcg_by_p = [], {p: [] for p in range(10)}
    hit_all, hit_by_p = [], {p: [] for p in range(10)}
    hits_count = 0

    for p in range(10):
        c = caches[p]
        pids_u = c["pool_ids"]
        y_u = np.asarray(c["pool_lnV"], dtype=np.float64)
        if scores_by_poly is None:
            sc_all = rng.standard_normal(len(c["states"]))
        else:
            sc_all = scores_by_poly[p]
        s_u = np.asarray(sc_all[pids_u], dtype=np.float64)
        rho = float(spearmanr(s_u, y_u).statistic)
        if np.isfinite(rho):
            rho_polys.append(rho)

        for g in c["groups"]:
            feas = g["feasible"]
            if int(feas.sum()) < 4:
                continue
            dlnv = np.asarray(g["dlnV"][feas], dtype=np.float64)
            lnv = np.asarray(g["lnV"][feas], dtype=np.float64)
            sc = np.asarray(sc_all[g["child_ids"][feas]], dtype=np.float64)
            sc_noisy = sc + rng.uniform(-1e-11, 1e-11, size=len(sc))
            rel_pos = np.maximum(0.0, dlnv)
            if float(np.max(rel_pos)) > 1e-6:
                nd = _ndcg_at_k(sc_noisy, rel_pos, min(16, max(1, len(sc) // 4)))
                if np.isfinite(nd):
                    ndcg_all.append(nd)
                    ndcg_by_p[p].append(nd)
                if len(sc) >= 8:
                    k25 = max(1, len(sc) // 4)
                    top_idx = set(np.argsort(-sc_noisy)[:k25].tolist())
                    best_true = float(np.max(lnv))
                    opt_set = set(np.nonzero(lnv >= best_true - 1e-9)[0].tolist())
                    hit = 1.0 if (top_idx & opt_set) else 0.0
                    hit_all.append(hit)
                    hit_by_p[p].append(hit)
                    hits_count += int(hit > 0.5)

    return {
        "spearman": _mean_se(rho_polys),
        "ndcg_pool": _mean_se(ndcg_all),
        "ndcg_poly": _mean_se([float(np.mean(ndcg_by_p[p])) for p in range(10) if ndcg_by_p[p]]),
        "hit25_pool": _mean_se(hit_all),
        "hit25_poly": _mean_se([float(np.mean(hit_by_p[p])) for p in range(10) if hit_by_p[p]]),
        "hits_count": int(hits_count),
        "hits_total": int(len(hit_all)),
    }


def _eval_raw_mse_calibration(raw_ckpt: Path, h50_caches: dict[int, dict], h50_scores: dict[int, np.ndarray], device: torch.device, batch_size: int = 64) -> dict:
    payload = torch.load(raw_ckpt, map_location=device, weights_only=False)
    mdl = build_surrogate_from_config(payload["config"], device=device)
    mdl.load_state_dict(payload["model"])
    mdl.eval()

    rng = np.random.default_rng(0)
    cal = {}
    with torch.no_grad():
        for h in (20, 25, 30):
            d = torch.load(STUDY / f"cache/volume_r2/dev_h11_{h}.pt", map_location="cpu", weights_only=False)
            static_by_poly = d["static_by_poly"]
            yt_all, yp_all = [], []
            for pid, pd in d["poly_data"].items():
                pids_u = pd["pool_ids"]
                y_u = np.asarray(pd["pool_utility"], dtype=np.float64)
                states = [pd["states"][int(i)] for i in pids_u]
                chunks = []
                for start in range(0, len(states), batch_size):
                    batch = collate_canonical_states(states[start : start + batch_size], static_by_poly=static_by_poly).to(device)
                    sc, _, _ = mdl(batch)
                    chunks.append(sc.double().cpu().numpy())
                yt_all.append(y_u)
                yp_all.append(np.concatenate(chunks))
            yt = np.concatenate(yt_all)
            yp = np.concatenate(yp_all)
            idx = rng.choice(len(yt), size=min(1500, len(yt)), replace=False)
            cal[f"h{h}"] = {
                "n": int(len(yt)),
                "bias": float(np.mean(yp - yt)),
                "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
                "yt_mean": float(np.mean(yt)),
                "yp_mean": float(np.mean(yp)),
                "yt_sample": yt[idx].tolist(),
                "yp_sample": yp[idx].tolist(),
            }

    yt50 = np.concatenate([np.asarray(h50_caches[p]["pool_lnV"], dtype=np.float64) for p in range(10)])
    yp50 = np.concatenate([np.asarray(h50_scores[p][h50_caches[p]["pool_ids"]], dtype=np.float64) for p in range(10)])
    idx50 = rng.choice(len(yt50), size=min(2500, len(yt50)), replace=False)
    cal["h50"] = {
        "n": int(len(yt50)),
        "bias": float(np.mean(yp50 - yt50)),
        "rmse": float(np.sqrt(np.mean((yp50 - yt50) ** 2))),
        "yt_mean": float(np.mean(yt50)),
        "yp_mean": float(np.mean(yp50)),
        "yt_sample": yt50[idx50].tolist(),
        "yp_sample": yp50[idx50].tolist(),
    }
    return cal


class _PoolConfigStub:
    def __init__(self, cfg: dict):
        self.labels = tuple(int(x) for x in cfg["labels"])
        self.points = tuple(tuple(int(v) for v in pt) for pt in cfg["points"])
        self.two_face_labels = tuple(tuple(int(x) for x in f) for f in cfg["two_face_labels"])


def _eval_quota_pool_s0(ckpt: Path, device: torch.device) -> dict:
    with zipfile.ZipFile(REPO / "eval/sweep/icml_revision_20261220/results/supplement/cyjump.zip") as zf:
        pool = json.loads(zf.read("cyjump/pool.json"))
    cfg = _PoolConfigStub(pool["configuration"])
    parent_rest = tuple((tuple(f), tuple(tuple(t) for t in tris)) for f, tris in pool["parent"])
    mutations = [
        (int(c["face"]), tuple(tuple(int(v) for v in t) for t in c["triangles"]))
        for c in pool["candidates"]
    ]
    scorer = SurrogateEnsembleScorer([ckpt], device=device)
    scores, _, _ = scorer.score_single_face_mutations(cfg, parent_rest, mutations)
    feas = [bool(c["feasible"]) for c in pool["candidates"]]
    feas_idx = [i for i, ok in enumerate(feas) if ok]
    feas_scores = np.asarray([scores[i] for i in feas_idx], dtype=np.float64)
    feas_faces = [int(pool["candidates"][i]["face"]) for i in feas_idx]
    sel_local = select_face_stratified(feas_scores, feas_faces, m=16, face_cap=1, rng=np.random.default_rng(0))
    sel_global = [feas_idx[i] for i in sel_local]
    return {
        "h": int(pool["h"]),
        "polytope_index": int(pool["polytope_index"]),
        "start_index": int(pool["start_index"]),
        "checkpoint": str(ckpt),
        "scores": [float(x) for x in scores],
        "feasible": feas,
        "selection": sel_global,
        "selected_dnas": [pool["candidates"][i]["dna"] for i in sel_global],
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-only", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw_ckpt = STUDY / "checkpoints/volume_r2_v3_loss_ablation/r2_v3_raw_mse_s0.pt"
    std_ckpt = STUDY / "checkpoints/volume_r2_v3_loss_ablation/r2_v3_std_mse_s0.pt"
    pair_ckpt = STUDY / "checkpoints/volume_r2_v3/r2_v3_s0.pt"

    if not args.pool_only:
        caches, raw_scores = _score_h50_cache(raw_ckpt, device)
        _, std_scores = _score_h50_cache(std_ckpt, device)
        _, pair_scores = _score_h50_cache(pair_ckpt, device)

        off = {
            "random": _eval_offline_exact_se(None, caches, seed=50),
            "raw_mse": _eval_offline_exact_se(raw_scores, caches, seed=50),
            "std_mse": _eval_offline_exact_se(std_scores, caches, seed=50),
            "pairwise_gap": _eval_offline_exact_se(pair_scores, caches, seed=50),
        }
        (OUT_DIR / "h50_loss_ablation_s0.json").write_text(json.dumps(off, indent=2), encoding="utf-8")
        print("=== SINGLE-MODEL (s0) OFFLINE h=50 LOSS ABLATION ===")
        for k, v in off.items():
            print(
                f"  {k:14s}: rho={v['spearman']['mean']:.4f}±{v['spearman']['stderr']:.4f} | "
                f"NDCG={v['ndcg_pool']['mean']:.4f}±{v['ndcg_poly']['stderr']:.4f} | "
                f"Hit@25%={100*v['hit25_pool']['mean']:.1f}±{100*v['hit25_poly']['stderr']:.1f}% ({v['hits_count']}/{v['hits_total']})"
            )

        cal = _eval_raw_mse_calibration(raw_ckpt, caches, raw_scores, device)
        (OUT_DIR / "raw_mse_calibration_s0.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print("=== SINGLE-MODEL (s0) DIRECT MSE CALIBRATION ===")
        for k in ("h20", "h25", "h30", "h50"):
            c = cal[k]
            print(f"  {k}: n={c['n']:5d} yt_mean={c['yt_mean']:.3f} yp_mean={c['yp_mean']:.3f} bias={c['bias']:+.3f} rmse={c['rmse']:.3f}")

    qp = _eval_quota_pool_s0(pair_ckpt, device)
    (OUT_DIR / "quota_pool_h35_p0_s0.json").write_text(json.dumps(qp, indent=2), encoding="utf-8")
    # Report top-16 face concentration
    feas_ids = sorted((i for i, ok in enumerate(qp["feasible"]) if ok), key=lambda i: -qp["scores"][i])
    with zipfile.ZipFile(REPO / "eval/sweep/icml_revision_20261220/results/supplement/cyjump.zip") as zf:
        pool = json.loads(zf.read("cyjump/pool.json"))
    top16_faces = [int(pool["candidates"][i]["face"]) for i in feas_ids[:16]]
    uniq = sorted(set(top16_faces))
    max_face = max(uniq, key=lambda f: top16_faces.count(f))
    print(f"=== SINGLE-MODEL (s0) QUOTA POOL h=35 p=0 s=0 ===")
    print(f"  feasible={len(feas_ids)} | Top-16 covers {len(uniq)}/12 faces, max {top16_faces.count(max_face)} edits on face {max_face}")


if __name__ == "__main__":
    main()
