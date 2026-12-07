"""Phase 0: Zero-new-query geometry diagnostic + State Surrogate 5-fold CV on h11=50 (poly0..9).

Usage:
  python phase0_offline_cv.py --diag
  python phase0_offline_cv.py --build --workers 10
  python phase0_offline_cv.py --train --variant v1_listnet --fold 0 --gpu 0
  python phase0_offline_cv.py --report
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    STUDY_DIR, WANDB_PROJECT, check_ram_cushion, cluster_bootstrap_summary,
    eval_polytope_global_and_breakthrough, group_right_tail_metrics,
)
from core.two_face_geometry_v2 import (  # noqa: E402
    FaceLocalGeometry, PolytopeStaticInvariants, StateV2Builder, StateV2Data,
    assemble_state_v2, build_static_invariants_from_points, collate_v2_states,
)
from core.two_face_invariant_features import merge_points  # noqa: E402
from models.cy_state_surrogate import StateSurrogateV1, StateSurrogateV2, group_ranking_loss  # noqa: E402

B1_RESULTS = REPO_ROOT / "runs" / "face_mutation_20261104" / "results"
OLD_CV_DATASET = REPO_ROOT / "runs" / "jump_rank_cv_20261104" / "dataset"
OLD_CV_RESULTS = REPO_ROOT / "runs" / "jump_rank_cv_20261104" / "results"
CACHE_DIR = STUDY_DIR / "cache" / "h11_50_states"
FOLDS = [(2 * i, 2 * i + 1) for i in range(5)]


# ---------------------------------------------------------------------------
# Step 0a: Geometry Diagnostic on B1 logs
# ---------------------------------------------------------------------------

def run_geometry_diagnostic() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    buckets = {"dlnV_gt_1": [], "dlnV_0_to_1": [], "dlnV_le_0": [], "infeasible": []}
    for path in sorted(B1_RESULTS.glob("face_mutation_*_budget1000_seed0_poly*/face_mutation_candidates.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                sd = row.get("face_symdiff")
                fd = row.get("flip_distance")
                if not row.get("feasible"):
                    buckets["infeasible"].append((sd, fd))
                    continue
                dv = row.get("dlnV")
                if dv is None:
                    continue
                item = (sd, fd, dv)
                if dv > 1.0:
                    buckets["dlnV_gt_1"].append(item)
                elif dv > 0.0:
                    buckets["dlnV_0_to_1"].append(item)
                else:
                    buckets["dlnV_le_0"].append(item)

    def _stats(items, has_dv=True):
        sds = np.array([x[0] for x in items if x[0] is not None], dtype=float)
        fds = np.array([x[1] for x in items if x[1] is not None], dtype=float)
        out = {
            "count": len(items),
            "symdiff_mean": float(sds.mean()) if len(sds) else None,
            "symdiff_p50": float(np.median(sds)) if len(sds) else None,
            "symdiff_p90": float(np.percentile(sds, 90)) if len(sds) else None,
            "flip_dist_mean": float(fds.mean()) if len(fds) else None,
            "flip_dist_p50": float(np.median(fds)) if len(fds) else None,
            "flip_dist_p90": float(np.percentile(fds, 90)) if len(fds) else None,
        }
        if has_dv and items:
            dvs = np.array([x[2] for x in items], dtype=float)
            out["dlnV_mean"] = float(dvs.mean())
            out["dlnV_p50"] = float(np.median(dvs))
            out["dlnV_p90"] = float(np.percentile(dvs, 90))
        return out

    summary = {
        "dlnV_gt_1": _stats(buckets["dlnV_gt_1"], True),
        "dlnV_0_to_1": _stats(buckets["dlnV_0_to_1"], True),
        "dlnV_le_0": _stats(buckets["dlnV_le_0"], True),
        "infeasible": _stats(buckets["infeasible"], False),
    }
    out_path = RESULTS_DIR / "phase0_geometry_diag.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Step 0b: Build State-Level Cache (v1 + v2) for poly0..9 from existing poly*.pt
# ---------------------------------------------------------------------------

def _attach_v1_fields(v2_data: StateV2Data, static_inv: PolytopeStaticInvariants,
                      face_geoms: list[FaceLocalGeometry]) -> StateV2Data:
    """Compute exact v1 point_x_inv (M,8) and face_x_inv (F,3) without duplicating edges."""
    m = static_inv.num_points
    pairings = static_inv.pairings
    faces_per_point = np.zeros(m, dtype=np.float32)
    for fpts in static_inv.face_point_indices:
        for p in fpts:
            faces_per_point[p] += 1.0
    pair_cols = [(pairings == v).sum(axis=1).astype(np.float32) for v in (-1, 0, 1, 2)]
    pair_cols.append((pairings >= 3).sum(axis=1).astype(np.float32))

    # Unique edge degree from point_edge_index (undirected edges = E/2)
    pe = v2_data.point_edge_index.numpy()
    deg = np.bincount(pe[1], minlength=m).astype(np.float32)
    # Distinct merged triangles containing each point
    tris = v2_data.triangle_points.numpy()
    uniq_tris = np.unique(np.sort(tris, axis=1), axis=0)
    tri_cnt = np.bincount(uniq_tris.ravel(), minlength=m).astype(np.float32)
    v1_pt = np.stack([faces_per_point, *pair_cols, deg, tri_cnt], axis=1).astype(np.float32)

    v1_face = np.stack([
        static_inv.face_static_inv[:, 0],
        np.array([fg.triangles_pt.shape[0] for fg in face_geoms], dtype=np.float32),
        static_inv.face_static_inv[:, 1],
    ], axis=1).astype(np.float32)

    v2_data.v1_point_x_inv = torch.from_numpy(v1_pt)
    v2_data.v1_face_x_inv = torch.from_numpy(v1_face)
    return v2_data


def _build_one_polytope(poly: int) -> dict:
    started = time.perf_counter()
    raw_groups = torch.load(OLD_CV_DATASET / f"poly{poly}.pt", map_location="cpu", weights_only=False)
    builder = StateV2Builder(max_polytopes=4, max_face_entries=100_000)

    # Extract static invariants once from the first parent's batch
    first_b = raw_groups[0]["batch"]
    coords = np.rint(first_b.x.double().numpy()).astype(np.int64)
    point_index_ref, unique_pts = merge_points(coords)
    node_face_ref = first_b.node_face.numpy().astype(np.int64)
    num_faces = int(first_b.num_faces)
    face_pts = [tuple(sorted(set(point_index_ref[node_face_ref == f].tolist()))) for f in range(num_faces)]
    static_inv = build_static_invariants_from_points(unique_pts, face_pts)

    unique_states: dict[tuple[int, ...], StateV2Data] = {}
    groups_out = []

    for rec in raw_groups:
        b = rec["batch"]
        idx = rec["index"]
        # Align merged points (same coordinate set, possibly different node ordering if any)
        rcoords = np.rint(b.x.double().numpy()).astype(np.int64)
        # Map each node directly to static_inv.points_int via coordinate lookup
        coord_to_pid = {tuple(row.tolist()): pid for pid, row in enumerate(static_inv.points_int)}
        node_to_pid = np.array([coord_to_pid[tuple(row.tolist())] for row in rcoords], dtype=np.int64)

        tri_verts = b.triangle_vertices.numpy().astype(np.int64)
        tri_face = b.triangle_face.numpy().astype(np.int64)
        parent_face_geoms: list[FaceLocalGeometry] = []
        parent_tris_by_face: list[tuple[tuple[int, int, int], ...]] = []
        parent_tri_ids_by_face: list[list[int]] = []
        for f in range(num_faces):
            f_ids = np.nonzero(tri_face == f)[0].tolist()
            parent_tri_ids_by_face.append(f_ids)
            tris_pt = tuple(sorted(tuple(sorted(int(node_to_pid[v]) for v in tri_verts[tid])) for tid in f_ids))
            parent_tris_by_face.append(tris_pt)
            parent_face_geoms.append(builder.get_face_geom(poly, static_inv, f, tris_pt))

        parent_dna = tuple(int(x) for x in rec["parent_dna"])
        if parent_dna not in unique_states:
            g_p = assemble_state_v2(static_inv, parent_face_geoms)
            _attach_v1_fields(g_p, static_inv, parent_face_geoms)
            unique_states[parent_dna] = g_p

        parent_lnV = float(math.log(rec["parent_objective"]))
        child_entries = []
        move_face = idx["move_face"].tolist()
        rem_ids = idx["removed_ids"]
        rem_move = idx["removed_move"]
        add_nodes = idx["added_nodes"]
        add_move = idx["added_move"]

        for m, ch in enumerate(rec["children"]):
            cdna = tuple(int(x) for x in ch["child_dna"])
            if cdna not in unique_states:
                f = int(move_face[m])
                rem_set = set(rem_ids[rem_move == m].tolist())
                kept_tris = [
                    tuple(sorted(int(node_to_pid[v]) for v in tri_verts[tid]))
                    for tid in parent_tri_ids_by_face[f] if tid not in rem_set
                ]
                added_tris = [
                    tuple(sorted(int(node_to_pid[v]) for v in row))
                    for row in add_nodes[add_move == m].numpy().tolist()
                ]
                new_tris_pt = tuple(sorted(kept_tris + added_tris))
                fg_child = builder.get_face_geom(poly, static_inv, f, new_tris_pt)
                c_geoms = list(parent_face_geoms)
                c_geoms[f] = fg_child
                g_c = assemble_state_v2(static_inv, c_geoms)
                _attach_v1_fields(g_c, static_inv, c_geoms)
                unique_states[cdna] = g_c

            feas = bool(ch["feasible"])
            obj = ch.get("objective")
            lnV = float(math.log(obj)) if (feas and obj is not None and obj > 0) else float("nan")
            dlnV = float(ch["dlnV"]) if (feas and ch.get("dlnV") is not None) else float("nan")
            child_entries.append({
                "dna": cdna,
                "feasible": feas,
                "lnV": lnV,
                "dlnV": dlnV,
                "symdiff": float(ch["face_symdiff"]),
            })

        groups_out.append({
            "poly": poly,
            "parent_dna": parent_dna,
            "parent_lnV": parent_lnV,
            "children": child_entries,
        })

    # Convert dna keys to integer state ids for ultra-fast batching
    dna_list = list(unique_states.keys())
    dna_to_id = {dna: i for i, dna in enumerate(dna_list)}
    states_list = [unique_states[dna] for dna in dna_list]
    for g in groups_out:
        g["parent_id"] = dna_to_id[g.pop("parent_dna")]
        g["child_ids"] = np.array([dna_to_id[c["dna"]] for c in g["children"]], dtype=np.int64)
        g["feasible"] = np.array([c["feasible"] for c in g["children"]], dtype=bool)
        g["lnV"] = np.array([c["lnV"] for c in g["children"]], dtype=np.float32)
        g["dlnV"] = np.array([c["dlnV"] for c in g["children"]], dtype=np.float32)
        g["symdiff"] = np.array([c["symdiff"] for c in g["children"]], dtype=np.float32)
        del g["children"]

    # Also build global pool of all feasible unique states on this polytope
    feas_lnv: dict[int, float] = {}
    for g in groups_out:
        for cid, ok, lv in zip(g["child_ids"], g["feasible"], g["lnV"]):
            if ok and np.isfinite(lv):
                feas_lnv[int(cid)] = float(lv)
        feas_lnv.setdefault(int(g["parent_id"]), float(g["parent_lnV"]))
    pool_ids = np.array(sorted(feas_lnv.keys()), dtype=np.int64)
    pool_lnv = np.array([feas_lnv[i] for i in pool_ids], dtype=np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_file = CACHE_DIR / f"poly{poly}.pt"
    torch.save({
        "poly": poly,
        "states": states_list,
        "groups": groups_out,
        "pool_ids": pool_ids,
        "pool_lnV": pool_lnv,
    }, out_file)
    elapsed = time.perf_counter() - started
    return {
        "poly": poly, "groups": len(groups_out), "unique_states": len(states_list),
        "feasible_pool": len(pool_ids), "sec": round(elapsed, 2),
    }


def build_all_caches(workers: int) -> None:
    import multiprocessing as mp

    check_ram_cushion(34.0, label="before phase0 cache build")
    with mp.get_context("spawn").Pool(min(workers, 10)) as pool:
        stats = pool.map(_build_one_polytope, list(range(10)))
    for row in stats:
        print(row, flush=True)


# ---------------------------------------------------------------------------
# Step 0c / Phase 1 Shared Training & Evaluation Engine
# ---------------------------------------------------------------------------

def load_poly_caches(polys: list[int] | None = None) -> dict[int, dict]:
    polys = list(range(10)) if polys is None else polys
    return {p: torch.load(CACHE_DIR / f"poly{p}.pt", map_location="cpu", weights_only=False) for p in polys}


def _make_model(variant: str, device: torch.device, dropout: float = 0.05):
    if variant.startswith("v1_"):
        return StateSurrogateV1(hidden_channels=64, mp_layers=4, readout_type="scale_invariant",
                                use_feas_head=("feas" in variant), dropout=dropout).to(device)
    if variant == "v2_circuits_only":
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, use_edge_circuits=True,
                                use_primal_dual=False, use_triangle_dual=False,
                                readout_type="scale_invariant", use_feas_head=False, dropout=dropout).to(device)
    if variant == "v2_circuits_pd":
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, use_edge_circuits=True,
                                use_primal_dual=True, use_triangle_dual=False,
                                readout_type="scale_invariant", use_feas_head=False, dropout=dropout).to(device)
    if variant.startswith("v2_full"):
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, triangle_layers=2, use_edge_circuits=True,
                                use_primal_dual=True, use_triangle_dual=True,
                                readout_type="scale_invariant", use_feas_head=("feas" in variant), dropout=dropout).to(device)
    raise ValueError(f"Unknown variant: {variant!r}")


def _loss_cfg(variant: str) -> tuple[str, float, float]:
    if "listnet_t025" in variant:
        return "listnet", 0.25, 0.0
    if "listnet" in variant:
        return "listnet", 0.5, 0.0
    if "mse" in variant:
        return "standardized_mse", 0.5, 0.0
    return "pairwise_top", 0.5, 1.5


def _score_polys(model, cache_by_poly: dict[int, dict], polys: list[int],
                 device: torch.device) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray | None]]:
    model.eval()
    scores_by_poly: dict[int, np.ndarray] = {}
    feas_by_poly: dict[int, np.ndarray | None] = {}
    with torch.no_grad():
        for p in sorted(set(polys)):
            states = cache_by_poly[p]["states"]
            sc_parts, fe_parts = [], []
            for start in range(0, len(states), 256):
                batch = collate_v2_states(states[start:start + 256]).to(device)
                sc, fe, _ = model(batch)
                sc_parts.append(sc.double().cpu().numpy())
                if fe is not None:
                    fe_parts.append(fe.double().cpu().numpy())
            scores_by_poly[p] = np.concatenate(sc_parts)
            feas_by_poly[p] = np.concatenate(fe_parts) if fe_parts else None
    return scores_by_poly, feas_by_poly


def _eval_groups(model, cache_by_poly: dict[int, dict], group_refs: list[tuple[int, int]],
                 device: torch.device, seed: int = 0) -> tuple[dict, list[dict], dict[int, np.ndarray], dict[int, np.ndarray | None]]:
    rng = np.random.default_rng(seed)
    needed_polys = sorted({p for p, _ in group_refs})
    scores_by_poly, feas_by_poly = _score_polys(model, cache_by_poly, needed_polys, device)

    per_group, poly_ids = [], []
    for p, gidx in group_refs:
        g = cache_by_poly[p]["groups"][gidx]
        cids = g["child_ids"]
        sc = scores_by_poly[p][cids]
        fe = feas_by_poly[p][cids] if feas_by_poly[p] is not None else None
        per_group.append(group_right_tail_metrics(
            sc, g["feasible"], g["dlnV"], g["symdiff"], rng, feas_scores=fe
        ))
        poly_ids.append(p)
    return cluster_bootstrap_summary(per_group, poly_ids, n_boot=2000, seed=seed), per_group, scores_by_poly, feas_by_poly


def train_one_fold(
    variant: str,
    fold: int,
    seed: int,
    gpu_id: int,
    *,
    out_subdir: str = "phase0",
    disjoint_val: bool = False,
    global_mix_ratio: float = 0.5,
    max_epochs: int = 40,
    patience: int = 8,
    lr: float = 3e-4,
    dropout: float = 0.05,
    weight_decay: float = 1e-4,
    feas_weight: float = 0.25,
    use_wandb: bool = True,
) -> dict:
    import wandb

    check_ram_cushion(34.0, label=f"train {variant} fold {fold}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    test_polys = set(FOLDS[fold])
    avail_polys = [p for p in range(10) if p not in test_polys]
    caches = load_poly_caches()

    val_polys: list[int] = []
    if disjoint_val:
        val_p = avail_polys[fold % len(avail_polys)]
        val_polys = [val_p]
        train_polys = [p for p in avail_polys if p != val_p]
        train_refs = [(p, idx) for p in train_polys for idx in range(len(caches[p]["groups"]))]
        val_refs = [(val_p, idx) for idx in range(len(caches[val_p]["groups"]))]
    else:
        train_polys = avail_polys
        split_rng = np.random.default_rng(1000 + fold)
        train_refs, val_refs = [], []
        for p in train_polys:
            n_g = len(caches[p]["groups"])
            perm = split_rng.permutation(n_g).tolist()
            n_val = max(1, int(round(0.10 * n_g)))
            for idx in perm[:n_val]:
                val_refs.append((p, idx))
            for idx in perm[n_val:]:
                train_refs.append((p, idx))
    test_refs = [(p, idx) for p in sorted(test_polys) for idx in range(len(caches[p]["groups"]))]

    model = _make_model(variant, device, dropout=dropout)
    loss_mode, tau, top_gamma = _loss_cfg(variant)
    use_feas = "feas" in variant
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    run_name = f"{out_subdir}_{variant}_f{fold}_s{seed}" if out_subdir != "phase0" else f"{variant}_f{fold}_s{seed}"
    wb_run = None
    if use_wandb:
        wb_run = wandb.init(
            project=WANDB_PROJECT,
            name=run_name,
            group=f"{out_subdir}_{variant}" if out_subdir != "phase0" else variant,
            config={
                "phase": out_subdir, "variant": variant, "fold": fold, "seed": seed,
                "disjoint_val": disjoint_val, "val_polys": val_polys,
                "loss_mode": loss_mode, "tau": tau, "top_gamma": top_gamma,
                "global_mix_ratio": global_mix_ratio, "lr": lr, "weight_decay": weight_decay,
                "max_epochs": max_epochs, "patience": patience, "use_feas": use_feas,
                **model.model_config,
            },
            reinit="finish_previous",
        )

    best_score = -1e9
    best_state = None
    best_epoch = 0
    bad = 0
    tr_rng = np.random.default_rng(seed * 100 + fold)
    history = []

    for epoch in range(1, max_epochs + 1):
        check_ram_cushion(32.0, label=f"{run_name} epoch {epoch}")
        t0 = time.perf_counter()
        model.train()

        epoch_items = [("local", p, gidx) for p, gidx in train_refs]
        n_global = int(round(len(train_refs) * global_mix_ratio))
        for _ in range(n_global):
            p = int(train_polys[int(tr_rng.integers(len(train_polys)))])
            epoch_items.append(("global", p, 24))
        tr_rng.shuffle(epoch_items)

        ep_losses = []
        batch_size_groups = 8
        grad_accum_steps = 2
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        for start in range(0, len(epoch_items), batch_size_groups):
            chunk = epoch_items[start:start + batch_size_groups]
            graphs, slices_info = [], []
            offset = 0
            for kind, p, arg in chunk:
                c = caches[p]
                if kind == "local":
                    g = c["groups"][arg]
                    cids = g["child_ids"]
                    feas = g["feasible"]
                    lnv = g["lnV"]
                    if feas.sum() < 2:
                        continue
                    if not use_feas:
                        cids = cids[feas]
                        lnv = lnv[feas]
                        feas = np.ones(len(cids), dtype=bool)
                    for cid in cids:
                        graphs.append(c["states"][int(cid)])
                    n_c = len(cids)
                    slices_info.append((offset, n_c, feas, lnv, use_feas))
                    offset += n_c
                else:
                    pool_ids = c["pool_ids"]
                    pool_lnv = c["pool_lnV"]
                    if len(pool_ids) < 4:
                        continue
                    k_samp = min(int(arg), len(pool_ids))
                    pick = tr_rng.choice(len(pool_ids), size=k_samp, replace=False)
                    for idx_p in pick:
                        graphs.append(c["states"][int(pool_ids[idx_p])])
                    feas = np.ones(k_samp, dtype=bool)
                    lnv = pool_lnv[pick]
                    slices_info.append((offset, k_samp, feas, lnv, False))
                    offset += k_samp

            if not slices_info:
                continue
            batch = collate_v2_states(graphs).to(device)
            scores_all, feas_all, _ = model(batch)

            losses = []
            for off, n_c, feas_np, lnv_np, has_infeas in slices_info:
                sc = scores_all[off:off + n_c]
                feas_t = torch.as_tensor(feas_np, dtype=torch.bool, device=device)
                y_t = torch.as_tensor(lnv_np[feas_np], dtype=torch.float32, device=device)
                l_rank = group_ranking_loss(sc[feas_t], y_t, mode=loss_mode, tau=tau, top_gamma=top_gamma)
                if use_feas and has_infeas and feas_all is not None:
                    f_pred = feas_all[off:off + n_c]
                    l_feas = F.binary_cross_entropy_with_logits(f_pred, feas_t.float())
                    losses.append(l_rank + feas_weight * l_feas)
                else:
                    losses.append(l_rank)

            loss = torch.stack(losses).mean()
            (loss / grad_accum_steps).backward()
            ep_losses.append(float(loss.item()))
            accum_count += 1
            if accum_count % grad_accum_steps == 0 or (start + batch_size_groups >= len(epoch_items)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_summary, _, val_sc, val_fe = _eval_groups(model, caches, val_refs, device, seed=100 + fold)
        val_gain = val_summary["topk_max_dlnV_gain"]["mean"]
        val_rho = val_summary["spearman_lnV"]["mean"]
        val_rec = val_summary["top1_recall_at_k"]["mean"]
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
            "val_gain": val_gain,
            "val_spearman": val_rho,
            "val_top1_recall_at_k": val_rec,
            "val_pos_hit_at_k": val_summary["pos_hit_at_k"]["mean"],
            "val_symdiff_p90": val_summary["selected_symdiff_p90"]["mean"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "sec": round(dt, 2),
        }
        if disjoint_val:
            val_gb = eval_polytope_global_and_breakthrough(
                val_sc, val_fe, caches, val_polys, seed=100 + fold, n_pools=50, n_boot=200
            )
            vg_gain = val_gb["global_128_to_16_gain"]["mean"]
            vg_rho = val_gb["global_spearman"]["mean"]
            vbt05 = val_gb["bt05_hit_at_25pct"]["mean"]
            row.update({
                "val_global_128_to_16_gain": vg_gain,
                "val_global_spearman": vg_rho,
                "val_bt05_hit25": vbt05,
            })
            sel_metric = vg_gain + 0.5 * vg_rho
            extra_msg = f" val_g128={vg_gain:+.3f} val_grho={vg_rho:+.3f} val_bt05={vbt05:.3f}"
        else:
            sel_metric = val_gain + 0.1 * val_rho
            extra_msg = ""

        if "feas_auc" in val_summary:
            row["val_feas_auc"] = val_summary["feas_auc"]["mean"]
        history.append(row)
        if wb_run is not None:
            wb_run.log(row, step=epoch)
        print(f"[{run_name}] ep={epoch:02d} loss={row['train_loss']:.4f} val_gain={val_gain:+.4f} "
              f"val_rho={val_rho:+.4f}{extra_msg} ({dt:.1f}s)", flush=True)

        if sel_metric > best_score + 1e-5:
            best_score = sel_metric
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    test_summary, test_per_group, test_sc, test_fe = _eval_groups(model, caches, test_refs, device, seed=200 + fold)
    test_gb = eval_polytope_global_and_breakthrough(
        test_sc, test_fe, caches, sorted(test_polys), seed=200 + fold, n_pools=100, n_boot=200
    )

    ckpt_dir = STUDY_DIR / "checkpoints" / out_subdir
    results_dir = STUDY_DIR / "results" / out_subdir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{variant}_f{fold}_s{seed}.pt"
    torch.save({"model": best_state, "config": model.model_config, "best_epoch": best_epoch}, ckpt_path)

    pred_out = {
        "phase": out_subdir, "variant": variant, "fold": fold, "seed": seed, "best_epoch": best_epoch,
        "test_summary": test_summary, "test_gb": test_gb,
        "test_scores": {int(p): arr.astype(np.float32) for p, arr in test_sc.items()},
        "test_feas_scores": {int(p): (arr.astype(np.float32) if arr is not None else None) for p, arr in test_fe.items()},
        "per_group": test_per_group,
        "poly_ids": [p for p, _ in test_refs],
        "wandb_url": wb_run.url if wb_run is not None else None,
        "history": history,
    }
    if wb_run is not None:
        wb_run.summary.update({
            "best_epoch": best_epoch,
            "test_gain": test_summary["topk_max_dlnV_gain"]["mean"],
            "test_spearman": test_summary["spearman_lnV"]["mean"],
            "test_global_spearman": test_gb["global_spearman"]["mean"],
            "test_global_128_to_16_gain": test_gb["global_128_to_16_gain"]["mean"],
            "test_bt05_hit25": test_gb["bt05_hit_at_25pct"]["mean"],
            "test_symdiff_p90": test_summary["selected_symdiff_p90"]["mean"],
        })
        wb_run.finish()

    # Save JSON without bulky numpy arrays; store arrays separately in .pt
    scores_pt = results_dir / f"{variant}_f{fold}_s{seed}_scores.pt"
    torch.save({"scores": pred_out.pop("test_scores"), "feas_scores": pred_out.pop("test_feas_scores")}, scores_pt)
    out_json = results_dir / f"{variant}_f{fold}_s{seed}.json"
    out_json.write_text(json.dumps(pred_out, indent=2), encoding="utf-8")
    return pred_out


def _pool_scores_dict(caches: dict[int, dict], kind: str) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(0)
    out = {}
    for p, c in caches.items():
        n_s = len(c["states"])
        if kind == "random":
            out[p] = rng.random(n_s)
        else:
            # Estimate state-level small_sd only per group via local dict (states lack single parent)
            out[p] = np.zeros(n_s, dtype=np.float64)
    return out


def eval_baselines_and_report(variants: list[str], *, out_subdir: str = "phase0") -> dict:
    results_dir = STUDY_DIR / "results" / out_subdir
    results_dir.mkdir(parents=True, exist_ok=True)
    caches = load_poly_caches()
    all_polys = list(range(10))
    all_refs = [(p, idx) for p in all_polys for idx in range(len(caches[p]["groups"]))]
    rng = np.random.default_rng(0)

    baselines = {}
    baselines_gb = {}
    for name in ("random", "heur_smaller_symdiff"):
        per_g, pids, local_map = [], [], {}
        for p, gidx in all_refs:
            g = caches[p]["groups"][gidx]
            scores = rng.random(len(g["child_ids"])) if name == "random" else -g["symdiff"]
            per_g.append(group_right_tail_metrics(scores, g["feasible"], g["dlnV"], g["symdiff"], rng))
            pids.append(p)
            local_map[(p, gidx)] = (scores, None)
        baselines[name] = cluster_bootstrap_summary(per_g, pids, n_boot=2000, seed=0)
        if name == "random":
            sc_pool = {p: rng.random(len(caches[p]["states"])) for p in all_polys}
            baselines_gb[name] = eval_polytope_global_and_breakthrough(sc_pool, None, caches, all_polys, seed=0)
        else:
            baselines_gb[name] = eval_polytope_global_and_breakthrough(None, None, caches, all_polys, local_scores_by_group=local_map, seed=0)

    old_rank_files = [
        OLD_CV_RESULTS / "heldout_scores_rescore_fold0_rank.pt",
        OLD_CV_RESULTS / "heldout_scores_rescore_fold1_rank.pt",
        OLD_CV_RESULTS / "heldout_scores_rescore_fold2_rank.pt",
        OLD_CV_RESULTS / "heldout_scores_folds3_4.pt",
    ]
    if all(p.exists() for p in old_rank_files):
        merged = {}
        for p in old_rank_files:
            merged.update(torch.load(p, map_location="cpu", weights_only=False)["rank"])
        if len(merged) == len(all_refs):
            per_g, pids, local_map = [], [], {}
            for idx_g, (p, gidx) in enumerate(all_refs):
                g = caches[p]["groups"][gidx]
                sc, _ = merged[idx_g]
                sc_np = np.asarray(sc, float)
                per_g.append(group_right_tail_metrics(sc_np, g["feasible"], g["dlnV"], g["symdiff"], rng))
                pids.append(p)
                local_map[(p, gidx)] = (sc_np, None)
            baselines["old_move_scorer_rank"] = cluster_bootstrap_summary(per_g, pids, n_boot=2000, seed=0)
            baselines_gb["old_move_scorer_rank"] = eval_polytope_global_and_breakthrough(None, None, caches, all_polys, local_scores_by_group=local_map, seed=0)

    old_rf_files = [
        OLD_CV_RESULTS / "heldout_scores_rescore_fold0_rank_feas.pt",
        OLD_CV_RESULTS / "heldout_scores_rescore_fold1_rank_feas.pt",
        OLD_CV_RESULTS / "heldout_scores_folds2_3_4.pt",
    ]
    if all(p.exists() for p in old_rf_files):
        merged = {}
        for p in old_rf_files:
            merged.update(torch.load(p, map_location="cpu", weights_only=False)["rank+feas"])
        if len(merged) == len(all_refs):
            per_g, pids, local_map = [], [], {}
            for idx_g, (p, gidx) in enumerate(all_refs):
                g = caches[p]["groups"][gidx]
                sc, fs = merged[idx_g]
                sc_np = np.asarray(sc, float)
                fs_np = np.asarray(fs, float) if fs is not None else None
                per_g.append(group_right_tail_metrics(sc_np, g["feasible"], g["dlnV"], g["symdiff"], rng, feas_scores=fs_np))
                pids.append(p)
                local_map[(p, gidx)] = (sc_np, fs_np)
            baselines["old_move_scorer_rank+feas"] = cluster_bootstrap_summary(per_g, pids, n_boot=2000, seed=0)
            baselines_gb["old_move_scorer_rank+feas"] = eval_polytope_global_and_breakthrough(None, None, caches, all_polys, local_scores_by_group=local_map, seed=0)

    report = {"baselines": baselines, "baselines_gb": baselines_gb, "variants": {}}
    ckpt_dir = STUDY_DIR / "checkpoints" / out_subdir
    for var in variants:
        pooled_groups, pooled_pids, urls = [], [], []
        sc_by_poly, fe_by_poly = {}, {}
        for f in range(5):
            matches = sorted(results_dir.glob(f"{var}_f{f}_s*.json"))
            if not matches:
                continue
            d = json.loads(matches[0].read_text())
            pooled_groups.extend(d["per_group"])
            pooled_pids.extend(d["poly_ids"])
            if d.get("wandb_url"):
                urls.append(d["wandb_url"])
            sp = results_dir / f"{var}_f{f}_s{d['seed']}_scores.pt"
            if sp.exists():
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                sc_by_poly.update(payload["scores"])
                fe_by_poly.update(payload["feas_scores"])
            elif (ckpt_dir / f"{var}_f{f}_s{d['seed']}.pt").exists():
                # Backwards compatibility for Phase 0 checkpoints without *_scores.pt
                dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                ck = torch.load(ckpt_dir / f"{var}_f{f}_s{d['seed']}.pt", map_location=dev, weights_only=False)
                mdl = _make_model(var, dev)
                mdl.load_state_dict(ck["model"])
                s_p, f_p = _score_polys(mdl, caches, list(FOLDS[f]), dev)
                sc_by_poly.update(s_p)
                fe_by_poly.update(f_p)

        if pooled_groups:
            gb = (eval_polytope_global_and_breakthrough(sc_by_poly, fe_by_poly, caches, all_polys, seed=0)
                  if len(sc_by_poly) == len(all_polys) else {})
            report["variants"][var] = {
                "summary": cluster_bootstrap_summary(pooled_groups, pooled_pids, n_boot=2000, seed=0),
                "gb": gb,
                "wandb_urls": urls,
            }

    out_file = results_dir / f"{out_subdir}_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n| Method | Global 128->16 gain | Global Spearman | BT(dlnV>0.5) Hit@25% | Local top25% gain | Symdiff P90 | Feas AUC |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
    rows_all = {k: (baselines[k], baselines_gb.get(k, {})) for k in baselines}
    for v, d in report["variants"].items():
        rows_all[v] = (d["summary"], d.get("gb", {}))
    for k, (loc, gb) in rows_all.items():
        gg = gb.get("global_128_to_16_gain", {})
        gr = gb.get("global_spearman", {})
        bt = gb.get("bt05_hit_at_25pct", {})
        l25 = gb.get("local_top25pct_gain", {})
        sd90 = loc["selected_symdiff_p90"]["mean"]
        fauc = loc.get("feas_auc", {}).get("mean")
        gg_s = f"{gg['mean']:+.3f} [{gg['ci_low']:+.3f},{gg['ci_high']:+.3f}]" if gg else "N/A (move-only)"
        gr_s = f"{gr['mean']:+.3f}" if gr else "N/A"
        bt_s = f"{bt['mean']:.3f}" if bt else "N/A"
        l25_s = f"{l25['mean']:+.3f}" if l25 else "N/A"
        fa_s = f"{fauc:.3f}" if fauc is not None and np.isfinite(fauc) else "—"
        print(f"| {k} | {gg_s} | {gr_s} | {bt_s} | {l25_s} | {sd90:.1f} | {fa_s} |", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag", action="store_true")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--variant", default="v1_pairwise")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-subdir", default="phase0")
    parser.add_argument("--disjoint-val", action="store_true")
    parser.add_argument("--global-mix-ratio", type=float, default=0.5)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--variants", nargs="+", default=["v1_listnet", "v1_pairwise"])
    args = parser.parse_args()

    if args.diag:
        run_geometry_diagnostic()
    if args.build:
        build_all_caches(args.workers)
    if args.train:
        train_one_fold(
            args.variant, args.fold, args.seed, args.gpu,
            out_subdir=args.out_subdir, disjoint_val=args.disjoint_val,
            global_mix_ratio=args.global_mix_ratio, max_epochs=args.max_epochs,
            patience=args.patience, lr=args.lr, dropout=args.dropout,
            weight_decay=args.weight_decay, use_wandb=not args.no_wandb,
        )
    if args.report:
        eval_baselines_and_report(args.variants, out_subdir=args.out_subdir)


if __name__ == "__main__":
    main()
