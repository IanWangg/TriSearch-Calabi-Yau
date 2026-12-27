"""Build canonical v3 cache for the 10 offline h11=50 polytopes and evaluate v3 checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval" / "sweep" / "zero_shot_prior_20261124" / "scripts"))

from core.canonical_two_face_geometry import (  # noqa: E402
    CanonicalStateBuilder,
    assemble_canonical_state,
    build_canonical_static_from_points,
    collate_canonical_states,
    pack_compact_canonical_state,
    pack_static_canonical,
)
from core.two_face_invariant_features import merge_points  # noqa: E402
from eval_standard_ml_metrics import compute_poly_standard_metrics  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402

OLD_CV_DATASET = REPO_ROOT / "runs" / "jump_rank_cv_20261104" / "dataset"
CACHE_DIR = REPO_ROOT / "eval" / "sweep" / "canonical_pairformer_20261222" / "cache" / "h11_50_v3"


def _build_one_h50(poly: int) -> str:
    out_path = CACHE_DIR / f"poly{poly}.pt"
    if out_path.exists() and out_path.stat().st_size > 0:
        return f"[SKIP] poly{poly}"
    t0 = time.perf_counter()
    raw_groups = torch.load(OLD_CV_DATASET / f"poly{poly}.pt", map_location="cpu", weights_only=False)
    builder = CanonicalStateBuilder(max_polytopes=4, max_face_entries=100_000)

    first_b = raw_groups[0]["batch"]
    coords = np.rint(first_b.x.double().numpy()).astype(np.int64)
    point_index_ref, unique_pts = merge_points(coords)
    node_face_ref = first_b.node_face.numpy().astype(np.int64)
    num_faces = int(first_b.num_faces)
    face_pts = [tuple(sorted(set(point_index_ref[node_face_ref == f].tolist()))) for f in range(num_faces)]
    static_inv = build_canonical_static_from_points(unique_pts, face_pts)
    coord_to_pid = {tuple(row.tolist()): pid for pid, row in enumerate(static_inv.points_int)}

    unique_states: dict[tuple[int, ...], dict] = {}
    groups_out = []

    for rec in raw_groups:
        b = rec["batch"]
        idx = rec["index"]
        rcoords = np.rint(b.x.double().numpy()).astype(np.int64)
        node_to_pid = np.array([coord_to_pid[tuple(row.tolist())] for row in rcoords], dtype=np.int64)

        tri_verts = b.triangle_vertices.numpy().astype(np.int64)
        tri_face = b.triangle_face.numpy().astype(np.int64)
        parent_locals = []
        parent_tri_ids_by_face = []
        for f in range(num_faces):
            f_ids = np.nonzero(tri_face == f)[0].tolist()
            parent_tri_ids_by_face.append(f_ids)
            tris_pt = tuple(sorted(tuple(sorted(int(node_to_pid[v]) for v in tri_verts[tid])) for tid in f_ids))
            parent_locals.append(builder.get_face_local(poly, static_inv, f, tris_pt))

        parent_dna = tuple(int(x) for x in rec["parent_dna"])
        if parent_dna not in unique_states:
            unique_states[parent_dna] = pack_compact_canonical_state(
                assemble_canonical_state(static_inv, parent_locals), poly
            )

        parent_lnV = float(math.log(rec["parent_objective"]))
        move_face = idx["move_face"].tolist()
        rem_ids = idx["removed_ids"]
        rem_move = idx["removed_move"]
        add_nodes = idx["added_nodes"]
        add_move = idx["added_move"]

        child_entries = []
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
                fg_child = builder.get_face_local(poly, static_inv, f, tuple(sorted(kept_tris + added_tris)))
                c_locals = list(parent_locals)
                c_locals[f] = fg_child
                unique_states[cdna] = pack_compact_canonical_state(
                    assemble_canonical_state(static_inv, c_locals), poly
                )
            feas = bool(ch["feasible"])
            obj = ch.get("objective")
            lnV = float(math.log(obj)) if (feas and obj is not None and obj > 0) else float("nan")
            dlnV = float(ch["dlnV"]) if (feas and ch.get("dlnV") is not None) else float("nan")
            child_entries.append({
                "dna": cdna, "feasible": feas, "lnV": lnV, "dlnV": dlnV, "symdiff": float(ch["face_symdiff"]),
            })

        groups_out.append({
            "poly": poly, "parent_dna": parent_dna, "parent_lnV": parent_lnV, "children": child_entries,
        })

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

    feas_lnv: dict[int, float] = {}
    for g in groups_out:
        feas_lnv[g["parent_id"]] = float(g["parent_lnV"])
        for cid, ok, lv in zip(g["child_ids"], g["feasible"], g["lnV"]):
            if ok and math.isfinite(float(lv)):
                feas_lnv[int(cid)] = float(lv)
    pool_ids = np.array(sorted(feas_lnv.keys()), dtype=np.int64)
    pool_lnv = np.array([feas_lnv[int(i)] for i in pool_ids], dtype=np.float32)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "poly": poly,
        "static": pack_static_canonical(static_inv),
        "states": states_list,
        "groups": groups_out,
        "pool_ids": pool_ids,
        "pool_lnV": pool_lnv,
    }, out_path)
    return f"[BUILT] poly{poly}: states={len(states_list)} groups={len(groups_out)} ({time.perf_counter()-t0:.1f}s)"


def eval_ckpts(ckpts: list[Path], device: torch.device, batch_size: int = 128) -> dict:
    models = []
    for cp in ckpts:
        payload = torch.load(cp, map_location=device, weights_only=False)
        mdl = build_surrogate_from_config(payload["config"], device=device)
        mdl.load_state_dict(payload["model"])
        mdl.eval()
        models.append(mdl)

    polys = list(range(10))
    cache = {}
    mean_scores = {}
    member_scores = {i: {} for i in range(len(models))}
    with torch.no_grad():
        for p in polys:
            pc = torch.load(CACHE_DIR / f"poly{p}.pt", map_location="cpu", weights_only=False)
            cache[p] = pc
            st_map = {p: pc["static"]}
            states = pc["states"]
            per_m = [[] for _ in models]
            for start in range(0, len(states), batch_size):
                batch = collate_canonical_states(states[start:start + batch_size], static_by_poly=st_map).to(device)
                for mi, mdl in enumerate(models):
                    sc, _, _ = mdl(batch)
                    per_m[mi].append(sc.double().cpu().numpy())
            normed = []
            for mi in range(len(models)):
                s = np.concatenate(per_m[mi])
                member_scores[mi][p] = s
                sd = s.std()
                if sd > 1e-8 and len(models) > 1:
                    s = (s - s.mean()) / sd
                normed.append(s)
            mean_scores[p] = np.mean(normed, axis=0)

    out = {"checkpoints": [str(c) for c in ckpts], "per_seed": {}}
    for mi in range(len(models)):
        out["per_seed"][f"s{mi}"] = compute_poly_standard_metrics(member_scores[mi], cache, polys, seed=50)
    out["ensemble"] = compute_poly_standard_metrics(mean_scores, cache, polys, seed=50)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    if args.build:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            for msg in pool.map(_build_one_h50, range(10)):
                print(msg, flush=True)
    if args.checkpoints:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        res = eval_ckpts([Path(p) for p in args.checkpoints], device)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        ens = res["ensemble"]
        print(
            f"[h50 zero-shot ensemble] Spearman={ens['spearman']['mean']:.4f} "
            f"NDCG={ens['ndcg_pool']['mean']:.4f} "
            f"Hit@25%={ens['hit25_opt']['mean']:.4f} "
            f"[{ens['hit25_opt']['ci_low']:.4f}, {ens['hit25_opt']['ci_high']:.4f}]",
            flush=True,
        )
        for sk, sd in res["per_seed"].items():
            print(
                f"  {sk}: Spearman={sd['spearman']['mean']:.4f} "
                f"NDCG={sd['ndcg_pool']['mean']:.4f} "
                f"Hit@25%={sd['hit25_opt']['mean']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
