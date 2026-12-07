"""Phase 2c / Phase 4: Build compact multi-scale caches (h11={20,25,30}) and train Zero-Shot Prior."""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    STUDY_DIR, WANDB_PROJECT, check_ram_cushion, wait_for_ram_cushion, cluster_bootstrap_summary,
    eval_polytope_global_and_breakthrough, group_right_tail_metrics,
)
from core.two_face_geometry_v2 import (  # noqa: E402
    StateV2Builder, collate_v2_states, pack_compact_v2_state,
)
from models.cy_state_surrogate import (  # noqa: E402
    StateSurrogateTabularMLP, StateSurrogateV1, StateSurrogateV2, build_surrogate_from_config, group_ranking_loss,
)

H11_VALUES = (20, 25, 30)


def _attach_v1_compact_fields(data, static_inv, face_geoms) -> None:
    """Attach exact v1 point_x_inv (M,8) and face_x_inv (F,3) matching phase0_offline_cv."""
    m = static_inv.num_points
    pairings = static_inv.pairings
    faces_per_point = np.zeros(m, dtype=np.float32)
    for fpts in static_inv.face_point_indices:
        for p in fpts:
            faces_per_point[p] += 1.0
    pair_cols = [(pairings == v).sum(axis=1).astype(np.float32) for v in (-1, 0, 1, 2)]
    pair_cols.append((pairings >= 3).sum(axis=1).astype(np.float32))
    pe = data.point_edge_index.numpy()
    deg = np.bincount(pe[1], minlength=m).astype(np.float32)
    tris = data.triangle_points.numpy()
    uniq_tris = np.unique(np.sort(tris, axis=1), axis=0)
    tri_cnt = np.bincount(uniq_tris.ravel(), minlength=m).astype(np.float32)
    v1_pt = np.stack([faces_per_point, *pair_cols, deg, tri_cnt], axis=1).astype(np.float32)
    v1_face = np.stack([
        static_inv.face_static_inv[:, 0],
        np.array([fg.triangles_pt.shape[0] for fg in face_geoms], dtype=np.float32),
        static_inv.face_static_inv[:, 1],
    ], axis=1).astype(np.float32)
    data.v1_point_x_inv = torch.from_numpy(v1_pt)
    data.v1_face_x_inv = torch.from_numpy(v1_face)


def _build_poly_worker(payload: tuple) -> bytes:
    p_idx, metas_by_tag, rows = payload
    first_meta = next(iter(metas_by_tag.values()))
    config = first_meta["configuration"]

    codebook_canon_by_tag: dict[str, list] = {}
    pos_to_canon_by_tag: dict[str, list[int]] = {}
    base_rest_by_tag: dict[str, tuple] = {}
    for tag, meta in metas_by_tag.items():
        codebook = meta["codebook"]
        interesting = meta["interesting"]
        codebook_canon_by_tag[tag] = [
            tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in codebook[f])
            for f in interesting
        ]
        pos_to_canon_by_tag[tag] = meta["pos_to_canon_face"]
        base_rest_by_tag[tag] = meta["base_restrictions"]

    def dna_to_rest(tag: str, dna: tuple[int, ...]) -> tuple:
        out = list(base_rest_by_tag[tag])
        pos_to_canon = pos_to_canon_by_tag[tag]
        cb_canon = codebook_canon_by_tag[tag]
        for pos, entry_idx in enumerate(dna):
            c_idx = pos_to_canon[pos]
            out[c_idx] = (out[c_idx][0], cb_canon[pos][entry_idx])
        return tuple(out)

    def rest_key(rest: tuple) -> tuple:
        return tuple(
            tuple(sorted(tuple(sorted(int(v) for v in t)) for t in tris))
            for _lbls, tris in rest
        )

    builder = StateV2Builder(max_polytopes=4, max_face_entries=100_000)
    static_inv = builder.get_static_from_configuration(config)
    l2p = static_inv.label_to_point

    def build_full_with_v1(rest):
        f_geoms = []
        for f_idx, (_lbls, tris) in enumerate(rest):
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in tris))
            f_geoms.append(builder.get_face_geom(config, static_inv, f_idx, tris_pt))
        from core.two_face_geometry_v2 import assemble_state_v2
        g = assemble_state_v2(static_inv, f_geoms)
        _attach_v1_compact_fields(g, static_inv, f_geoms)
        return g

    # Pre-attach v1 fields cleanly using face_x[:, 1] (num triangles = expm1) or direct triangle count
    def attach_v1_from_v2(g):
        m = static_inv.num_points
        pairings = static_inv.pairings
        faces_per_point = np.zeros(m, dtype=np.float32)
        for fpts in static_inv.face_point_indices:
            for p in fpts:
                faces_per_point[p] += 1.0
        pair_cols = [(pairings == v).sum(axis=1).astype(np.float32) for v in (-1, 0, 1, 2)]
        pair_cols.append((pairings >= 3).sum(axis=1).astype(np.float32))
        pe = g.point_edge_index.numpy()
        deg = np.bincount(pe[1], minlength=m).astype(np.float32)
        tris = g.triangle_points.numpy()
        uniq_tris = np.unique(np.sort(tris, axis=1), axis=0)
        tri_cnt = np.bincount(uniq_tris.ravel(), minlength=m).astype(np.float32)
        v1_pt = np.stack([faces_per_point, *pair_cols, deg, tri_cnt], axis=1).astype(np.float32)
        t_per_face = np.bincount(g.triangle_face.numpy(), minlength=static_inv.num_faces).astype(np.float32)
        v1_face = np.stack([
            static_inv.face_static_inv[:, 0],
            t_per_face,
            static_inv.face_static_inv[:, 1],
        ], axis=1).astype(np.float32)
        g.v1_point_x_inv = torch.from_numpy(v1_pt)
        g.v1_face_x_inv = torch.from_numpy(v1_face)

    unique_states: dict[tuple, dict] = {}
    pool_lnv_map: dict[tuple, float] = {}
    # Group candidate records by (round_tag, start_index, generation_index, parent_dna)
    grouped: dict[tuple, list[dict]] = {}
    for rec in rows:
        tag = rec.get("round_tag", "r1")
        dna = tuple(int(x) for x in rec["dna"])
        if rec["generation_index"] == -1:
            if rec["feasible"] and rec["lnV"] is not None:
                rest = dna_to_rest(tag, dna)
                rkey = rest_key(rest)
                pool_lnv_map[rkey] = float(rec["lnV"])
                if rkey not in unique_states:
                    g0 = build_full_with_v1(rest)
                    unique_states[rkey] = pack_compact_v2_state(g0, p_idx)
            continue
        if rec["feasible"] and rec["lnV"] is not None:
            rkey = rest_key(dna_to_rest(tag, dna))
            pool_lnv_map[rkey] = float(rec["lnV"])
        key = (tag, int(rec["start_index"]), int(rec["generation_index"]), tuple(int(x) for x in rec["parent_dna"]))
        grouped.setdefault(key, []).append(rec)

    groups_out = []
    # Deduplicate work by (round_tag, parent_dna) batches for speed while preserving per-round codebooks
    by_parent: dict[tuple[str, tuple[int, ...]], list[tuple[tuple, list[dict]]]] = {}
    for key, ch_list in grouped.items():
        by_parent.setdefault((key[0], key[3]), []).append((key, ch_list))

    for (tag, parent_dna), g_items in by_parent.items():
        parent_rest = dna_to_rest(tag, parent_dna)
        parent_rkey = rest_key(parent_rest)
        if parent_rkey not in unique_states:
            gp = build_full_with_v1(parent_rest)
            unique_states[parent_rkey] = pack_compact_v2_state(gp, p_idx)

        pos_to_canon = pos_to_canon_by_tag[tag]
        cb_canon = codebook_canon_by_tag[tag]

        # Gather all unseen single-face children vs rare crossover/multi-face children of this parent
        mut_list, mut_rkeys, extra_items = [], [], []
        for _key, ch_list in g_items:
            for ch in ch_list:
                cdna = tuple(int(x) for x in ch["dna"])
                crest = dna_to_rest(tag, cdna)
                crkey = rest_key(crest)
                if crkey in unique_states:
                    continue
                diffs = [i for i, (a, b) in enumerate(zip(parent_dna, cdna)) if a != b]
                if len(diffs) == 1:
                    pos = diffs[0]
                    c_idx = pos_to_canon[pos]
                    new_tris = cb_canon[pos][cdna[pos]]
                    mut_list.append((c_idx, new_tris))
                    mut_rkeys.append(crkey)
                    unique_states[crkey] = {}  # reserve so not queued twice
                else:
                    extra_items.append((crkey, crest))
                    unique_states[crkey] = {}

        if mut_list:
            built = builder.build_parent_and_children_from_restrictions(config, parent_rest, mut_list)
            for crkey, gc in zip(mut_rkeys, built):
                attach_v1_from_v2(gc)
                unique_states[crkey] = pack_compact_v2_state(gc, p_idx)
        for crkey, crest in extra_items:
            gc = build_full_with_v1(crest)
            unique_states[crkey] = pack_compact_v2_state(gc, p_idx)

        for _key, ch_list in g_items:
            groups_out.append({
                "parent_rkey": parent_rkey,
                "children": [(rest_key(dna_to_rest(tag, tuple(int(x) for x in c["dna"]))), c) for c in ch_list],
            })

    rkey_list = list(unique_states.keys())
    rkey_to_id = {rk: i for i, rk in enumerate(rkey_list)}
    states_list = [unique_states[rk] for rk in rkey_list]

    final_groups = []
    for g in groups_out:
        ch_pairs = g["children"]
        cids = np.array([rkey_to_id[crk] for crk, _c in ch_pairs], dtype=np.int64)
        feas = np.array([bool(c["feasible"]) for _crk, c in ch_pairs], dtype=bool)
        lnv = np.array([float(c["lnV"]) if (c["feasible"] and c["lnV"] is not None) else float("nan") for _crk, c in ch_pairs], dtype=np.float32)
        dlnv = np.array([float(c["dlnV"]) if (c["feasible"] and c["dlnV"] is not None) else float("nan") for _crk, c in ch_pairs], dtype=np.float32)
        sd = np.array([float(c["face_symdiff"]) for _crk, c in ch_pairs], dtype=np.float32)
        final_groups.append({
            "parent_id": rkey_to_id[g["parent_rkey"]],
            "child_ids": cids,
            "feasible": feas,
            "lnV": lnv,
            "dlnV": dlnv,
            "symdiff": sd,
        })

    pool_pairs = sorted((rkey_to_id[rk], lv) for rk, lv in pool_lnv_map.items() if rk in rkey_to_id)
    pool_ids = np.array([x[0] for x in pool_pairs], dtype=np.int64)
    pool_lnv = np.array([x[1] for x in pool_pairs], dtype=np.float32)

    static_dict = {
        "facet_x": torch.from_numpy(static_inv.facet_static_inv.copy()),
        "pf_edge_index": torch.from_numpy(static_inv.pf_edge_index.copy()),
        "pf_edge_attr": torch.from_numpy(static_inv.pf_edge_attr.copy()),
    }
    payload = {
        "poly_index": p_idx,
        "poly_cache": {
            "states": states_list,
            "groups": final_groups,
            "pool_ids": pool_ids,
            "pool_lnV": pool_lnv,
        },
        "static": static_dict,
    }
    # Serialize to a single bytes buffer to avoid thousands of /dev/shm tensor FDs across mp.Pool
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def build_cache_for_split(split: str, h11: int, traj_dirs: list[Path], cache_dir: Path, workers: int) -> None:
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"build_cache {split} h11={h11}")
    t0 = time.perf_counter()
    poly_meta_by_tag: dict[str, dict[int, dict]] = {}
    rows_by_poly: dict[int, list[dict]] = {}

    for r_i, tdir in enumerate(traj_dirs):
        meta_path = tdir / f"{split}_h11_{h11}_polytopes.pt"
        jsonl_path = tdir / f"{split}_h11_{h11}.jsonl"
        if not meta_path.exists() or not jsonl_path.exists():
            continue
        tag = f"r{r_i + 1}"
        m_dict = torch.load(meta_path, map_location="cpu", weights_only=False)
        poly_meta_by_tag[tag] = {int(k): v for k, v in m_dict.items()}
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["round_tag"] = tag
                rows_by_poly.setdefault(int(rec["polytope_index"]), []).append(rec)

    payloads = [
        (
            p_idx,
            {tag: m[p_idx] for tag, m in poly_meta_by_tag.items() if p_idx in m},
            rows_by_poly[p_idx],
        )
        for p_idx in sorted(rows_by_poly.keys())
    ]
    poly_data, static_by_poly = {}, {}
    total_states, total_groups = 0, 0
    with mp.get_context("spawn").Pool(min(workers, max(1, len(payloads))), maxtasksperchild=4) as pool:
        for raw_bytes in pool.imap_unordered(_build_poly_worker, payloads):
            res = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
            p_idx = int(res["poly_index"])
            poly_data[p_idx] = res["poly_cache"]
            static_by_poly[p_idx] = res["static"]
            total_states += len(res["poly_cache"]["states"])
            total_groups += len(res["poly_cache"]["groups"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{split}_h11_{h11}.pt"
    torch.save({
        "split": split, "h11": h11,
        "poly_data": poly_data, "static_by_poly": static_by_poly,
    }, out_path)
    print(f"[CACHE {split} h11={h11}] polys={len(poly_data)} states={total_states} groups={total_groups} "
          f"({time.perf_counter()-t0:.1f}s) -> {out_path}", flush=True)


def build_all_caches(traj_dirs: list[Path], cache_dir: Path, workers: int) -> None:
    for split in ("train", "dev"):
        for h11 in H11_VALUES:
            build_cache_for_split(split, h11, traj_dirs, cache_dir, workers)


def _load_split(cache_dir: Path, split: str) -> tuple[dict[int, dict], dict[int, dict], dict[int, list[int]]]:
    caches: dict[int, dict] = {}
    static_by_poly: dict[int, dict] = {}
    polys_by_h11: dict[int, list[int]] = {}
    for h11 in H11_VALUES:
        payload = torch.load(cache_dir / f"{split}_h11_{h11}.pt", map_location="cpu", weights_only=False)
        static_by_poly.update(payload["static_by_poly"])
        p_list = sorted(payload["poly_data"].keys())
        polys_by_h11[h11] = p_list
        for p in p_list:
            caches[p] = payload["poly_data"][p]
    return caches, static_by_poly, polys_by_h11


def _make_model(variant: str, device: torch.device, dropout: float = 0.10):
    if variant in ("v1_control", "v1_pairwise", "v1_pairwise_dv"):
        return StateSurrogateV1(hidden_channels=64, mp_layers=4, readout_type="scale_invariant",
                                use_feas_head=False, dropout=dropout).to(device)
    if variant == "v1_feas":
        return StateSurrogateV1(hidden_channels=64, mp_layers=4, readout_type="scale_invariant",
                                use_feas_head=True, dropout=dropout).to(device)
    if variant == "v2_circuits_only":
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, use_edge_circuits=True,
                                use_primal_dual=False, use_triangle_dual=False,
                                readout_type="scale_invariant", use_feas_head=False, dropout=dropout).to(device)
    if variant in ("v2_circuits_pd", "v2_circuits_pd_raw_mse", "v2_circuits_pd_std_mse", "v2_circuits_pd_pair_unif"):
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, use_edge_circuits=True,
                                use_primal_dual=True, use_triangle_dual=False,
                                readout_type="scale_invariant", use_feas_head=False, dropout=dropout).to(device)
    if variant == "v2_circuits_pd_feas":
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, use_edge_circuits=True,
                                use_primal_dual=True, use_triangle_dual=False,
                                readout_type="scale_invariant", use_feas_head=True, dropout=dropout).to(device)
    if variant == "tabular_mlp":
        return StateSurrogateTabularMLP(hidden_channels=128, emb_channels=64, num_layers=4,
                                        use_feas_head=False, dropout=dropout).to(device)
    if variant.startswith("v2_full"):
        return StateSurrogateV2(hidden_channels=64, mp_layers=4, triangle_layers=2, use_edge_circuits=True,
                                use_primal_dual=True, use_triangle_dual=True,
                                readout_type="scale_invariant", use_feas_head=("feas" in variant), dropout=dropout).to(device)
    raise ValueError(f"Unknown variant: {variant!r}")


def _loss_cfg(variant: str) -> tuple[str, float, float]:
    if "listnet" in variant:
        return "listnet", 0.5, 0.0
    if "raw_mse" in variant:
        return "raw_mse", 0.5, 0.0
    if "mse" in variant:
        return "standardized_mse", 0.5, 0.0
    if "pair_unif" in variant:
        return "pairwise_top", 0.5, 0.0
    return "pairwise_top", 0.5, 1.5


def _score_models_on_polys(
    models: list, caches: dict[int, dict], static_by_poly: dict[int, dict] | None,
    polys: list[int], device: torch.device,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray | None]]:
    for m in models:
        m.eval()
    scores_by_poly: dict[int, np.ndarray] = {}
    feas_by_poly: dict[int, np.ndarray | None] = {}
    with torch.no_grad():
        for p in polys:
            states = caches[p]["states"]
            model_sc = [[] for _ in models]
            model_fe = [[] for _ in models]
            for start in range(0, len(states), 256):
                batch = collate_v2_states(states[start:start + 256], static_by_poly=static_by_poly).to(device)
                for mi, mdl in enumerate(models):
                    sc, fe, _ = mdl(batch)
                    model_sc[mi].append(sc.double().cpu().numpy())
                    if fe is not None:
                        model_fe[mi].append(fe.double().cpu().numpy())
            per_model_all = []
            for mi in range(len(models)):
                s = np.concatenate(model_sc[mi])
                # Standardize each model within-polytope before averaging ensemble
                st = s.std()
                if st > 1e-8 and len(models) > 1:
                    s = (s - s.mean()) / st
                per_model_all.append(s)
            scores_by_poly[p] = np.mean(per_model_all, axis=0)
            if all(len(mf) > 0 for mf in model_fe):
                feas_by_poly[p] = np.mean([np.concatenate(mf) for mf in model_fe], axis=0)
            else:
                feas_by_poly[p] = None
    return scores_by_poly, feas_by_poly


def train_prior(args) -> dict:
    import wandb

    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"train_prior {args.run_name}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_caches, tr_static, tr_by_h11 = _load_split(cache_dir, "train")
    dv_caches, dv_static, dv_by_h11 = _load_split(cache_dir, "dev")

    tr_groups_by_h11 = {
        h11: [(p, idx) for p in tr_by_h11[h11] for idx in range(len(tr_caches[p]["groups"])) if tr_caches[p]["groups"][idx]["feasible"].sum() >= 2]
        for h11 in H11_VALUES
    }
    n_per_h11 = int(np.median([len(v) for v in tr_groups_by_h11.values()]))

    model = _make_model(args.variant, device, dropout=args.dropout)
    loss_mode, tau, top_gamma = _loss_cfg(args.variant)
    use_feas = "feas" in args.variant
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-5)

    wb_run = None
    if not args.no_wandb:
        wb_run = wandb.init(
            project=WANDB_PROJECT,
            name=args.run_name,
            group=args.wandb_group or args.variant,
            config={
                "phase": args.wandb_group or "phase2",
                "variant": args.variant, "seed": args.seed,
                "loss_mode": loss_mode, "tau": tau, "top_gamma": top_gamma,
                "global_mix_ratio": args.global_mix_ratio, "lr": args.lr,
                "weight_decay": args.weight_decay, "max_epochs": args.max_epochs,
                "patience": args.patience, "n_per_h11_epoch": n_per_h11,
                **model.model_config,
            },
            reinit="finish_previous",
        )

    best_score = -1e9
    best_state = None
    best_epoch = 0
    bad = 0
    tr_rng = np.random.default_rng(args.seed * 97 + 13)
    history = []
    all_dev_polys = [p for h in H11_VALUES for p in dv_by_h11[h]]

    for epoch in range(1, args.max_epochs + 1):
        check_ram_cushion(32.0, label=f"{args.run_name} ep {epoch}")
        t0 = time.perf_counter()
        model.train()

        epoch_items = []
        n_global_each = int(round(n_per_h11 * args.global_mix_ratio))
        for h11 in H11_VALUES:
            g_list = tr_groups_by_h11[h11]
            replace = len(g_list) < n_per_h11
            pick_idx = tr_rng.choice(len(g_list), size=n_per_h11, replace=replace)
            for idx in pick_idx:
                p, gidx = g_list[int(idx)]
                epoch_items.append(("local", p, gidx))
            p_list = tr_by_h11[h11]
            for _ in range(n_global_each):
                p = int(p_list[int(tr_rng.integers(len(p_list)))])
                epoch_items.append(("global", p, 24))
        tr_rng.shuffle(epoch_items)

        ep_losses = []
        batch_size_groups = args.batch_groups
        grad_accum = args.grad_accum
        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0

        for start in range(0, len(epoch_items), batch_size_groups):
            chunk = epoch_items[start:start + batch_size_groups]
            graphs, slices_info = [], []
            offset = 0
            for kind, p, arg in chunk:
                c = tr_caches[p]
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
            batch = collate_v2_states(graphs, static_by_poly=tr_static).to(device)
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
                    losses.append(l_rank + args.feas_weight * l_feas)
                else:
                    losses.append(l_rank)

            loss = torch.stack(losses).mean()
            (loss / grad_accum).backward()
            ep_losses.append(float(loss.item()))
            accum_cnt += 1
            if accum_cnt % grad_accum == 0 or (start + batch_size_groups >= len(epoch_items)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        dev_sc, dev_fe = _score_models_on_polys([model], dv_caches, dv_static, all_dev_polys, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(ep_losses)), "lr": float(optimizer.param_groups[0]["lr"])}
        g_gains, g_rhos, bts = [], [], []
        for h11 in H11_VALUES:
            gb = eval_polytope_global_and_breakthrough(
                dev_sc, dev_fe, dv_caches, dv_by_h11[h11], seed=100 + h11, n_pools=50, n_boot=200
            )
            row[f"dev_h{h11}_g128_gain"] = gb["global_128_to_16_gain"]["mean"]
            row[f"dev_h{h11}_grho"] = gb["global_spearman"]["mean"]
            row[f"dev_h{h11}_bt05"] = gb["bt05_hit_at_25pct"]["mean"]
            g_gains.append(gb["global_128_to_16_gain"]["mean"])
            g_rhos.append(gb["global_spearman"]["mean"])
            bts.append(gb["bt05_hit_at_25pct"]["mean"])
        macro_gain = float(np.mean(g_gains))
        macro_rho = float(np.mean(g_rhos))
        macro_bt = float(np.mean(bts))
        sel_metric = macro_gain + 0.5 * macro_rho
        dt = time.perf_counter() - t0
        row.update({
            "dev_macro_g128_gain": macro_gain,
            "dev_macro_grho": macro_rho,
            "dev_macro_bt05": macro_bt,
            "sec": round(dt, 2),
        })
        history.append(row)
        if wb_run is not None:
            wb_run.log(row, step=epoch)
        print(f"[{args.run_name}] ep={epoch:02d} loss={row['train_loss']:.4f} "
              f"dev_g128={macro_gain:+.3f} (20/25/30={row['dev_h20_g128_gain']:+.2f}/{row['dev_h25_g128_gain']:+.2f}/{row['dev_h30_g128_gain']:+.2f}) "
              f"dev_rho={macro_rho:+.3f} bt05={macro_bt:.3f} ({dt:.1f}s)", flush=True)

        if sel_metric > best_score + 1e-5:
            best_score = sel_metric
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(best_state)
    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save({"model": best_state, "config": model.model_config, "best_epoch": best_epoch}, ckpt_path)
    sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    final_dev = evaluate_checkpoints([ckpt_path], cache_dir, device, tag=args.run_name)
    out = {
        "run_name": args.run_name, "variant": args.variant, "seed": args.seed,
        "best_epoch": best_epoch, "ckpt_path": str(ckpt_path), "ckpt_sha256": sha256,
        "wandb_url": wb_run.url if wb_run is not None else None,
        "dev_eval": final_dev["dev"], "h11_50_eval": final_dev.get("h11_50"),
        "history": history,
    }
    if wb_run is not None:
        wb_run.summary.update({
            "best_epoch": best_epoch,
            "ckpt_sha256": sha256,
            "dev_all_g128_gain": final_dev["dev"]["all"]["gb"]["global_128_to_16_gain"]["mean"],
            "dev_all_grho": final_dev["dev"]["all"]["gb"]["global_spearman"]["mean"],
            "dev_all_bt05": final_dev["dev"]["all"]["gb"]["bt05_hit_at_25pct"]["mean"],
            "h50_g128_gain": final_dev.get("h11_50", {}).get("gb", {}).get("global_128_to_16_gain", {}).get("mean"),
            "h50_grho": final_dev.get("h11_50", {}).get("gb", {}).get("global_spearman", {}).get("mean"),
        })
        wb_run.finish()

    (out_dir / f"{args.run_name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {ckpt_path} (sha256={sha256[:12]})", flush=True)
    return out


def _eval_local_and_gb(scores_by_poly, feas_by_poly, caches, poly_list, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    per_g, pids = [], []
    for p in poly_list:
        for g in caches[p]["groups"]:
            if g["feasible"].sum() < 2:
                continue
            cids = g["child_ids"]
            sc = scores_by_poly[p][cids]
            fe = feas_by_poly[p][cids] if feas_by_poly[p] is not None else None
            per_g.append(group_right_tail_metrics(sc, g["feasible"], g["dlnV"], g["symdiff"], rng, feas_scores=fe))
            pids.append(p)
    return {
        "local": cluster_bootstrap_summary(per_g, pids, n_boot=2000, seed=seed),
        "gb": eval_polytope_global_and_breakthrough(scores_by_poly, feas_by_poly, caches, poly_list, seed=seed),
    }


def evaluate_checkpoints(ckpts: list[Path], cache_dir: Path, device: torch.device, *, tag: str) -> dict:
    dv_caches, dv_static, dv_by_h11 = _load_split(cache_dir, "dev")
    models = []
    for cp in ckpts:
        payload = torch.load(cp, map_location=device, weights_only=False)
        mdl = build_surrogate_from_config(payload["config"], device=device)
        mdl.load_state_dict(payload["model"])
        mdl.eval()
        models.append(mdl)

    all_dev_polys = [p for h in H11_VALUES for p in dv_by_h11[h]]
    dev_sc, dev_fe = _score_models_on_polys(models, dv_caches, dv_static, all_dev_polys, device)
    dev_res = {}
    for h11 in H11_VALUES:
        dev_res[f"h{h11}"] = _eval_local_and_gb(dev_sc, dev_fe, dv_caches, dv_by_h11[h11], seed=10 + h11)
    dev_res["all"] = _eval_local_and_gb(dev_sc, dev_fe, dv_caches, all_dev_polys, seed=0)
    del dv_caches, dv_static, dev_sc, dev_fe
    gc.collect()

    out = {"tag": tag, "checkpoints": [str(p) for p in ckpts], "dev": dev_res}

    # Bonus strict zero-shot extrapolation check on unseen h11=50 (poly0..9), streamed one polytope at a time
    h50_dir = STUDY_DIR / "cache" / "h11_50_states"
    if (h50_dir / "poly0.pt").exists():
        h50_meta: dict[int, dict] = {}
        h50_sc: dict[int, np.ndarray] = {}
        h50_fe: dict[int, np.ndarray | None] = {}
        for p in range(10):
            c = torch.load(h50_dir / f"poly{p}.pt", map_location="cpu", weights_only=False)
            sc_p, fe_p = _score_models_on_polys(models, {p: c}, None, [p], device)
            h50_sc.update(sc_p)
            h50_fe.update(fe_p)
            h50_meta[p] = {"groups": c["groups"], "pool_ids": c["pool_ids"], "pool_lnV": c["pool_lnV"]}
            del c
            gc.collect()
        out["h11_50"] = _eval_local_and_gb(h50_sc, h50_fe, h50_meta, list(range(10)), seed=50)
    return out


def eval_ensemble_report(args) -> dict:
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    dv_caches, _, dv_by_h11 = _load_split(cache_dir, "dev")
    all_dev_polys = [p for h in H11_VALUES for p in dv_by_h11[h]]
    rng = np.random.default_rng(0)

    # Baselines on dev
    rand_sc = {p: rng.random(len(dv_caches[p]["states"])) for p in all_dev_polys}
    rand_res = {"tag": "random", "dev": {"all": _eval_local_and_gb(rand_sc, {p: None for p in all_dev_polys}, dv_caches, all_dev_polys, seed=0)}}
    local_sd = {}
    per_g_sd, pids_sd = [], []
    for p in all_dev_polys:
        for gidx, g in enumerate(dv_caches[p]["groups"]):
            if g["feasible"].sum() < 2:
                continue
            sc = -g["symdiff"]
            local_sd[(p, gidx)] = (sc, None)
            per_g_sd.append(group_right_tail_metrics(sc, g["feasible"], g["dlnV"], g["symdiff"], rng))
            pids_sd.append(p)
    sd_res = {
        "tag": "heur_smaller_symdiff",
        "dev": {"all": {
            "local": cluster_bootstrap_summary(per_g_sd, pids_sd, n_boot=2000, seed=0),
            "gb": eval_polytope_global_and_breakthrough(None, None, dv_caches, all_dev_polys, local_scores_by_group=local_sd, seed=0),
        }},
    }

    prefix = args.eval_prefix
    specs = [
        (f"{prefix}_v1_s0", [ckpt_dir / f"{prefix}_v1_s0.pt"]),
        (f"{prefix}_v2_s0", [ckpt_dir / f"{prefix}_v2_s0.pt"]),
        (f"{prefix}_v2_feas_s0", [ckpt_dir / f"{prefix}_v2_feas_s0.pt"]),
        (f"{prefix}_v2_ens3", [ckpt_dir / f"{prefix}_v2_s{s}.pt" for s in (0, 1, 2)]),
    ]
    rows = [rand_res, sd_res]
    for tag, paths in specs:
        if all(p.exists() for p in paths):
            rows.append(evaluate_checkpoints(paths, cache_dir, device, tag=tag))

    summary_path = out_dir / f"{prefix}_dev_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n| Method | Dev Global 128->16 gain | Dev Global Spearman | Dev BT>0.5 Hit@25% | Dev Symdiff P90 | Zero-Shot h11=50 rho / 128->16 |", flush=True)
    print("|---|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        all_d = r["dev"]["all"]
        gb = all_d["gb"]
        loc = all_d["local"]
        gg = gb.get("global_128_to_16_gain", {})
        gr = gb.get("global_spearman", {})
        bt = gb.get("bt05_hit_at_25pct", {})
        sd90 = loc["selected_symdiff_p90"]["mean"]
        h50 = r.get("h11_50", {}).get("gb", {})
        h50_s = (f"{h50['global_spearman']['mean']:+.3f} / {h50['global_128_to_16_gain']['mean']:+.3f}"
                 if h50 and "global_spearman" in h50 else "N/A")
        gg_s = f"{gg['mean']:+.3f} [{gg['ci_low']:+.3f},{gg['ci_high']:+.3f}]" if gg else "N/A"
        gr_s = f"{gr['mean']:+.3f}" if gr else "N/A"
        print(f"| {r['tag']} | {gg_s} | {gr_s} | {bt['mean']:.3f} | {sd90:.1f} | {h50_s} |", flush=True)
    return {"summary": rows, "path": str(summary_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-cache", action="store_true")
    parser.add_argument("--traj-dir", default=str(STUDY_DIR / "data" / "trajectories_r1"))
    parser.add_argument("--extra-traj-dir", default=None)
    parser.add_argument("--cache-dir", default=str(STUDY_DIR / "cache" / "r1_states"))
    parser.add_argument("--workers", type=int, default=32)

    parser.add_argument("--train", action="store_true")
    parser.add_argument("--run-name", default="r1_v2_s0")
    parser.add_argument("--wandb-group", default="phase2_r1")
    parser.add_argument("--variant", default="v2_full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-dir", default=str(STUDY_DIR / "results" / "phase2"))
    parser.add_argument("--ckpt-dir", default=str(STUDY_DIR / "checkpoints" / "phase2"))
    parser.add_argument("--global-mix-ratio", type=float, default=0.5)
    parser.add_argument("--max-epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--feas-weight", type=float, default=0.25)
    parser.add_argument("--batch-groups", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--no-wandb", action="store_true")

    parser.add_argument("--eval-ensemble", action="store_true")
    parser.add_argument("--eval-prefix", default="r1")
    args = parser.parse_args()

    if args.build_cache:
        tdirs = [Path(args.traj_dir)]
        if args.extra_traj_dir:
            tdirs.append(Path(args.extra_traj_dir))
        build_all_caches(tdirs, Path(args.cache_dir), args.workers)
    if args.train:
        train_prior(args)
    if args.eval_ensemble:
        eval_ensemble_report(args)


if __name__ == "__main__":
    main()
