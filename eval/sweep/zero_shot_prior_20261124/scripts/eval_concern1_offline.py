"""Offline controlled comparison of Batch Selection Rules (Concern 1) on dev (h11=20,25,30) & OOD h11=50.

Measures exact set-level utility E[max_{i in S} y_i], Breakthrough Hit (dlnV > 0.5),
and face diversity on identical candidate pools using the frozen r2_v2_ens3 prior.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import STUDY_DIR, cluster_bootstrap_summary, expected_max_random  # noqa: E402
from core.two_face_geometry_v2 import collate_v2_states  # noqa: E402
from eval.algorithm.surrogate_face_befs import (  # noqa: E402
    build_dpp_similarity_kernel,
    build_face_identity_kernel,
    select_dpp_greedy_map,
    select_face_stratified,
    select_kdpp_exact,
    select_plackett_luce_gumbel,
)
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402


def _infer_mutated_face(parent_state: dict, child_state: dict) -> int | None:
    """Identify mutated canonical 2-face index by comparing per-face dynamic features / triangle counts."""
    pf = parent_state["face_x"]
    cf = child_state["face_x"]
    diff = (pf - cf).abs().max(dim=1).values
    changed = torch.nonzero(diff > 1e-6, as_tuple=False).flatten()
    if changed.numel() == 1:
        return int(changed[0].item())
    # Fallback: compare triangle sets per face if face_x summary statistics happened to collide
    n_faces = int(parent_state["num_faces"])
    p_tf = parent_state["triangle_face"]
    c_tf = child_state["triangle_face"]
    p_tp = parent_state["triangle_points"]
    c_tp = child_state["triangle_points"]
    changed_exact = []
    for f in range(n_faces):
        pt = p_tp[p_tf == f]
        ct = c_tp[c_tf == f]
        if pt.shape != ct.shape or not torch.equal(pt, ct):
            changed_exact.append(f)
            if len(changed_exact) > 1:
                break
    return changed_exact[0] if len(changed_exact) == 1 else (changed_exact[0] if changed_exact else None)


def _score_and_embed_poly(models: list, states: list[dict], static_by_poly: dict | None, device: torch.device):
    n_models = len(models)
    model_sc = [[] for _ in range(n_models)]
    model_emb = [[] for _ in range(n_models)]
    with torch.no_grad():
        for start in range(0, len(states), 256):
            batch = collate_v2_states(states[start:start + 256], static_by_poly=static_by_poly).to(device)
            for mi, mdl in enumerate(models):
                sc, _, emb = mdl(batch)
                model_sc[mi].append(sc.double().cpu().numpy())
                model_emb[mi].append(emb.double().cpu().numpy())
    per_sc = []
    per_emb = []
    for mi in range(n_models):
        s = np.concatenate(model_sc[mi], axis=0)
        st = s.std()
        if st > 1e-8 and n_models > 1:
            s = (s - s.mean()) / st
        per_sc.append(s)
        per_emb.append(np.concatenate(model_emb[mi], axis=0))
    return np.mean(per_sc, axis=0), per_emb


def _select_indices(
    rule: str,
    scores: np.ndarray,
    delta_emb: np.ndarray,
    raw_emb: np.ndarray,
    faces: list[int | None],
    m: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(scores)
    if m >= n:
        return np.arange(n, dtype=np.int64)
    if rule == "random":
        return rng.choice(n, size=m, replace=False)
    if rule == "random_face_strat_c1":
        return select_face_stratified(rng.random(n), faces, m, face_cap=1, rng=rng)
    if rule == "top_m":
        return np.lexsort((rng.random(n), -scores))[:m]
    if rule == "top_m_plus_rand2":
        r_keep = min(2, max(0, m - 1))
        t_keep = m - r_keep
        order = np.lexsort((rng.random(n), -scores))
        top_part = order[:t_keep]
        rest_part = order[t_keep:]
        if r_keep > 0 and len(rest_part) > 0:
            return np.concatenate([top_part, rng.choice(rest_part, size=min(r_keep, len(rest_part)), replace=False)])
        return top_part
    if rule == "plackett_luce":
        return select_plackett_luce_gumbel(scores, m, ess_mult=2.0, rng=rng)
    if rule == "dpp_map":
        sim_k = build_dpp_similarity_kernel(delta_emb, sigma=0.7)
        return select_dpp_greedy_map(scores, sim_k, m, dpp_lambda=1.0, rng=rng)
    if rule == "dpp_raw":
        sim_k = build_dpp_similarity_kernel(raw_emb, sigma=0.7)
        return select_dpp_greedy_map(scores, sim_k, m, dpp_lambda=1.0, rng=rng)
    if rule == "dpp_face_id":
        sim_k = build_face_identity_kernel(faces, same_face_sim=0.70)
        return select_dpp_greedy_map(scores, sim_k, m, dpp_lambda=1.0, rng=rng)
    if rule == "kdpp":
        sim_k = build_dpp_similarity_kernel(delta_emb, sigma=0.7)
        return select_kdpp_exact(scores, sim_k, m, ess_mult=2.0, rng=rng)
    if rule == "face_strat_c1":
        return select_face_stratified(scores, faces, m, face_cap=1, rng=rng)
    if rule == "face_strat_c2":
        return select_face_stratified(scores, faces, m, face_cap=2, rng=rng)
    raise ValueError(f"Unknown rule: {rule}")


RULES = (
    "random",
    "random_face_strat_c1",
    "top_m",
    "plackett_luce",
    "dpp_raw",
    "dpp_face_id",
    "face_strat_c1",
    "dpp_map",
)


def evaluate_polytope_pools(poly_records: list[tuple[int, dict, np.ndarray, list[np.ndarray]]], *, mc_draws: int = 16) -> dict:
    """Evaluate all selection rules on multi-group merged parent pools & global 128->16 pools."""
    torch.set_num_threads(1)
    # Precompute pool & group arrays once across all rules to avoid redundant PyTorch CPU ops
    prepared = []
    prep_rng = np.random.default_rng(2026)
    for p_idx, p_cache, sc_all, embs_all in poly_records:
        states = p_cache["states"]
        pids = np.asarray(p_cache["pool_ids"], dtype=np.int64)
        plnv = np.asarray(p_cache["pool_lnV"], dtype=np.float64)
        g_pools = []
        if len(pids) >= 32:
            pool_k = min(128, len(pids))
            pick_k = min(16, pool_k)
            for _ in range(50):
                sub = prep_rng.choice(len(pids), size=pool_k, replace=False)
                s_ids = pids[sub]
                y = plnv[sub]
                sm = sc_all[s_ids]
                sm = (sm - sm.mean()) / (sm.std() + 1e-8)
                de_list, re_list = [], []
                for me in embs_all:
                    e_sub = me[s_ids]
                    rnrm = np.linalg.norm(e_sub, axis=1, keepdims=True)
                    re_list.append(np.where(rnrm > 1e-12, e_sub / np.maximum(rnrm, 1e-12), 0.0))
                    de = e_sub - e_sub.mean(axis=0, keepdims=True)
                    nrm = np.linalg.norm(de, axis=1, keepdims=True)
                    de_list.append(np.where(nrm > 1e-12, de / np.maximum(nrm, 1e-12), 0.0))
                psi = np.concatenate(de_list, axis=1)
                psi /= np.maximum(np.linalg.norm(psi, axis=1, keepdims=True), 1e-12)
                rpsi = np.concatenate(re_list, axis=1)
                rpsi /= np.maximum(np.linalg.norm(rpsi, axis=1, keepdims=True), 1e-12)
                ref_st = states[int(s_ids[0])]
                faces = [_infer_mutated_face(ref_st, states[int(cid)]) for cid in s_ids]
                erand = expected_max_random(np.sort(y), pick_k)
                g_pools.append((y, sm, psi, rpsi, faces, pick_k, erand))

        loc_groups = []
        for g in p_cache["groups"]:
            feas = np.asarray(g["feasible"], dtype=bool)
            n_f = int(feas.sum())
            if n_f < 8:
                continue
            cids = np.asarray(g["child_ids"], dtype=np.int64)[feas]
            dvs = np.asarray(g["dlnV"], dtype=np.float64)[feas]
            if not np.isfinite(dvs).all():
                continue
            parent_id = int(g["parent_id"])
            p_st = states[parent_id]
            faces = [_infer_mutated_face(p_st, states[int(cid)]) for cid in cids]
            sm = sc_all[cids]
            sm = (sm - sm.mean()) / (sm.std() + 1e-8)
            de_list, re_list = [], []
            for me in embs_all:
                ec = me[cids]
                rnrm = np.linalg.norm(ec, axis=1, keepdims=True)
                re_list.append(np.where(rnrm > 1e-12, ec / np.maximum(rnrm, 1e-12), 0.0))
                de = ec - me[parent_id:parent_id + 1]
                nrm = np.linalg.norm(de, axis=1, keepdims=True)
                de_list.append(np.where(nrm > 1e-12, de / np.maximum(nrm, 1e-12), 0.0))
            psi = np.concatenate(de_list, axis=1)
            psi /= np.maximum(np.linalg.norm(psi, axis=1, keepdims=True), 1e-12)
            rpsi = np.concatenate(re_list, axis=1)
            rpsi /= np.maximum(np.linalg.norm(rpsi, axis=1, keepdims=True), 1e-12)
            k_sel = max(2, n_f // 4)
            erand = expected_max_random(np.sort(dvs), k_sel)
            loc_groups.append((dvs, sm, psi, rpsi, faces, k_sel, erand))
        prepared.append((p_idx, g_pools, loc_groups))

    results = {}
    for rule in RULES:
        rng = np.random.default_rng(2026)
        group_rows, group_pids = [], []
        global_gains = []

        for p_idx, g_pools, loc_groups in prepared:
            if g_pools:
                p_gains = [
                    float(y[_select_indices(rule, sm, psi, rpsi, faces, pick_k, rng)].max()) - erand
                    for y, sm, psi, rpsi, faces, pick_k, erand in g_pools
                ]
                global_gains.append(float(np.mean(p_gains)))

            for dvs, sm, psi, rpsi, faces, k_sel, erand in loc_groups:
                is_stoch = rule in ("random", "random_face_strat_c1", "top_m_plus_rand2", "plackett_luce", "kdpp")
                n_rep = mc_draws if is_stoch else 1
                max_dvs, bt_hits, uface_fracs = [], [], []
                for _ in range(n_rep):
                    ch = _select_indices(rule, sm, psi, rpsi, faces, k_sel, rng)
                    cdv = dvs[ch]
                    max_dvs.append(float(cdv.max()))
                    if (dvs > 0.5).any():
                        bt_hits.append(float((cdv > 0.5).any()))
                    ch_faces = {faces[int(i)] if faces[int(i)] is not None else -int(i) - 1 for i in ch}
                    uface_fracs.append(len(ch_faces) / float(k_sel))

                row = {
                    "topk_max_dlnV": float(np.mean(max_dvs)),
                    "topk_max_dlnV_gain": float(np.mean(max_dvs) - erand),
                    "spearman_lnV": float(np.mean(uface_fracs)),  # reuse slot for unique_face_ratio
                    "recall_top1": 0.0,
                    "top1_recall_at_k": float(np.mean(bt_hits)) if bt_hits else float("nan"),
                    "pos_hit_at_k": float(np.mean([float(v > 0.0) for v in max_dvs])) if (dvs > 0.0).any() else float("nan"),
                    "selected_symdiff_p50": 0.0,
                    "selected_symdiff_p90": 0.0,
                    "auc_score": 0.0,
                }
                group_rows.append(row)
                group_pids.append(p_idx)

        loc = cluster_bootstrap_summary(group_rows, group_pids, n_boot=2000, seed=42)
        g_arr = np.asarray(global_gains, dtype=np.float64)
        brng = np.random.default_rng(99)
        b_draws = brng.integers(0, len(g_arr), size=(2000, len(g_arr)))
        g_ci = np.percentile(g_arr[b_draws].mean(axis=1), [2.5, 97.5])
        results[rule] = {
            "global_128_to_16_gain": {"mean": float(g_arr.mean()), "ci_low": float(g_ci[0]), "ci_high": float(g_ci[1])},
            "local_25pct_gain": loc["topk_max_dlnV_gain"],
            "bt05_hit_at_25pct": loc["top1_recall_at_k"],
            "unique_face_ratio": loc["spearman_lnV"],
        }
    return results


def main() -> None:
    device = torch.device("cuda:7" if torch.cuda.is_available() and torch.cuda.device_count() > 7 else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    ckpts = [STUDY_DIR / "checkpoints" / "phase4" / f"r2_v2_s{i}.pt" for i in range(3)]
    models = []
    for cp in ckpts:
        payload = torch.load(cp, map_location=device, weights_only=False)
        mdl = build_surrogate_from_config(payload["config"], device=device)
        mdl.load_state_dict(payload["model"])
        mdl.eval()
        models.append(mdl)

    # 1. Dev (h11 = 20, 25, 30)
    dev_records = []
    for h11 in (20, 25, 30):
        payload = torch.load(STUDY_DIR / "cache" / "r2_states" / f"dev_h11_{h11}.pt", map_location="cpu", weights_only=False)
        static = payload["static_by_poly"]
        for p in sorted(payload["poly_data"].keys()):
            pc = payload["poly_data"][p]
            sc, embs = _score_and_embed_poly(models, pc["states"], static, device)
            dev_records.append((int(p), pc, sc, embs))
        del payload
        gc.collect()
    dev_res = evaluate_polytope_pools(dev_records)
    del dev_records
    gc.collect()

    # 2. Unseen OOD h11 = 50 (poly0..9)
    h50_records = []
    for p in range(10):
        pc = torch.load(STUDY_DIR / "cache" / "h11_50_states" / f"poly{p}.pt", map_location="cpu", weights_only=False)
        sc, embs = _score_and_embed_poly(models, pc["states"], None, device)
        h50_records.append((int(p), pc, sc, embs))
    h50_res = evaluate_polytope_pools(h50_records)

    out = {"dev_all": dev_res, "ood_h11_50": h50_res}
    out_path = STUDY_DIR / "results" / "concern1_offline_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for split_name, split_res in (("DEV h11={20,25,30} (59 polys)", dev_res), ("ZERO-SHOT OOD h11=50 (10 polys)", h50_res)):
        print(f"\n=== {split_name} ===")
        print("| Rule | Global 128->16 Gain [95% CI] | Local 25% Gain [95% CI] | BT>0.5 Hit@25% | Unique Face Ratio |")
        print("|---|---:|---:|---:|---:|")
        for rule in RULES:
            r = split_res[rule]
            gg = r["global_128_to_16_gain"]
            lg = r["local_25pct_gain"]
            bt = r["bt05_hit_at_25pct"]
            uf = r["unique_face_ratio"]
            print(
                f"| {rule} | {gg['mean']:+.3f} [{gg['ci_low']:+.3f}, {gg['ci_high']:+.3f}] | "
                f"{lg['mean']:+.3f} [{lg['ci_low']:+.3f}, {lg['ci_high']:+.3f}] | "
                f"{bt['mean']:.3f} [{bt['ci_low']:.3f}, {bt['ci_high']:.3f}] | {uf['mean']:.3f} |"
            )


if __name__ == "__main__":
    main()
