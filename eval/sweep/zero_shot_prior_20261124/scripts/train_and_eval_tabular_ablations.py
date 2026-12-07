"""Train 3-seed TabularMLP & GBDT invariant rankers on r2_states and run offline DPP kernel diagnostics."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    STUDY_DIR,
)
from core.two_face_geometry_v2 import collate_v2_states  # noqa: E402
from eval.algorithm.surrogate_face_befs import (  # noqa: E402
    build_dpp_similarity_kernel,
    build_face_identity_kernel,
    select_dpp_greedy_map,
    select_face_stratified,
    select_plackett_luce_gumbel,
)
from models.cy_state_surrogate import build_surrogate_from_config, extract_tabular_v2_features  # noqa: E402
from phase2_train_prior import _eval_local_and_gb, _load_split, evaluate_checkpoints  # noqa: E402


def extract_split_tabular_arrays(caches: dict[int, dict], static_by_poly: dict[int, dict] | None,
                                 poly_list: list[int], device: torch.device) -> dict[int, np.ndarray]:
    feats_by_poly: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for p in poly_list:
            states = caches[p]["states"]
            parts = []
            for start in range(0, len(states), 512):
                batch = collate_v2_states(states[start:start + 512], static_by_poly=static_by_poly).to(device)
                parts.append(extract_tabular_v2_features(batch).cpu().numpy())
            feats_by_poly[p] = np.concatenate(parts, axis=0)
    return feats_by_poly


def train_and_eval_gbdt(cache_dir: Path, device: torch.device, out_path: Path) -> dict:
    t0 = time.perf_counter()
    tr_caches, tr_static, tr_by_h11 = _load_split(cache_dir, "train")
    all_tr_polys = [p for h in (20, 25, 30) for p in tr_by_h11[h]]
    tr_feats = extract_split_tabular_arrays(tr_caches, tr_static, all_tr_polys, device)

    xs, ys, ws = [], [], []
    for p in all_tr_polys:
        c = tr_caches[p]
        pids = np.asarray(c["pool_ids"], dtype=np.int64)
        plnv = np.asarray(c["pool_lnV"], dtype=np.float64)
        if len(pids) < 4:
            continue
        mu = float(plnv.mean())
        sd = max(float(plnv.std()), 0.5)
        ymax = float(plnv.max())
        z = (plnv - mu) / sd
        # Top-heavy sample weights matching pairwise_top emphasis
        w = 0.25 + np.exp(1.5 * np.clip((plnv - ymax) / sd, -6.0, 0.0))
        xs.append(tr_feats[p][pids])
        ys.append(z)
        ws.append(w)

    X_tr = np.concatenate(xs, axis=0)
    y_tr = np.concatenate(ys, axis=0)
    w_tr = np.concatenate(ws, axis=0)
    del tr_caches, tr_static, tr_feats, xs, ys, ws
    gc.collect()

    models = []
    for s in (0, 1, 2):
        reg = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
            min_samples_leaf=30, l2_regularization=1.0, random_state=100 + s,
        )
        reg.fit(X_tr, y_tr, sample_weight=w_tr)
        models.append(reg)
    print(f"[GBDT] Trained 3-seed HistGBDT on {X_tr.shape[0]} labeled states x {X_tr.shape[1]} features in {time.perf_counter()-t0:.1f}s", flush=True)
    del X_tr, y_tr, w_tr
    gc.collect()

    def _predict_polys(caches_d, static_d, p_list):
        f_map = extract_split_tabular_arrays(caches_d, static_d, p_list, device)
        sc_map, fe_map = {}, {}
        for p in p_list:
            preds = []
            for m in models:
                pr = m.predict(f_map[p]).astype(np.float64)
                st = pr.std()
                if st > 1e-8:
                    pr = (pr - pr.mean()) / st
                preds.append(pr)
            sc_map[p] = np.mean(preds, axis=0)
            fe_map[p] = None
        return sc_map, fe_map

    dv_caches, dv_static, dv_by_h11 = _load_split(cache_dir, "dev")
    all_dv = [p for h in (20, 25, 30) for p in dv_by_h11[h]]
    dv_sc, dv_fe = _predict_polys(dv_caches, dv_static, all_dv)
    dev_res = {f"h{h}": _eval_local_and_gb(dv_sc, dv_fe, dv_caches, dv_by_h11[h], seed=10 + h) for h in (20, 25, 30)}
    dev_res["all"] = _eval_local_and_gb(dv_sc, dv_fe, dv_caches, all_dv, seed=0)
    del dv_caches, dv_static
    gc.collect()

    h50_meta, h50_sc, h50_fe = {}, {}, {}
    h50_dir = STUDY_DIR / "cache" / "h11_50_states"
    for p in range(10):
        c = torch.load(h50_dir / f"poly{p}.pt", map_location="cpu", weights_only=False)
        sc_p, fe_p = _predict_polys({p: c}, None, [p])
        h50_sc.update(sc_p)
        h50_fe.update(fe_p)
        h50_meta[p] = {"groups": c["groups"], "pool_ids": c["pool_ids"], "pool_lnV": c["pool_lnV"]}
        del c
        gc.collect()
    h50_res = _eval_local_and_gb(h50_sc, h50_fe, h50_meta, list(range(10)), seed=50)

    res = {"tag": "r2_gbdt_ens3", "dev": dev_res, "h11_50": h50_res}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GBDT] dev g128={dev_res['all']['gb']['global_128_to_16_gain']['mean']:+.3f} "
          f"rho={dev_res['all']['gb']['global_spearman']['mean']:+.3f} "
          f"bt05={dev_res['all']['gb']['bt05_hit_at_25pct']['mean']:.3f} | "
          f"h50 g128={h50_res['gb']['global_128_to_16_gain']['mean']:+.3f} "
          f"rho={h50_res['gb']['global_spearman']['mean']:+.3f} "
          f"bt05={h50_res['gb']['bt05_hit_at_25pct']['mean']:.3f}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--gbdt-only", action="store_true")
    parser.add_argument("--eval-mlp-ens", action="store_true")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cache_dir = STUDY_DIR / "cache" / "r2_states"
    out_dir = STUDY_DIR / "results" / "review_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.gbdt_only or not args.eval_mlp_ens:
        train_and_eval_gbdt(cache_dir, device, out_dir / "r2_gbdt_ens3.json")

    if args.eval_mlp_ens:
        ckpts = [STUDY_DIR / "checkpoints" / "review_ablations" / f"r2_mlp_s{s}.pt" for s in (0, 1, 2)]
        res = evaluate_checkpoints(ckpts, cache_dir, device, tag="r2_mlp_ens3")
        (out_dir / "r2_mlp_ens3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        dv = res["dev"]["all"]["gb"]
        h50 = res["h11_50"]["gb"]
        print(f"[TabularMLP Ens3] dev g128={dv['global_128_to_16_gain']['mean']:+.3f} "
              f"rho={dv['global_spearman']['mean']:+.3f} bt05={dv['bt05_hit_at_25pct']['mean']:.3f} | "
              f"h50 g128={h50['global_128_to_16_gain']['mean']:+.3f} "
              f"rho={h50['global_spearman']['mean']:+.3f} bt05={h50['bt05_hit_at_25pct']['mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
