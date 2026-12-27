"""Evaluate V3_Extensive vs V3 vs V3_Mori_NoSize vs V3.5b on WGC h50/h60 global + local 1-face pools."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129" / "scripts"))

from core.canonical_two_face_geometry import (  # noqa: E402
    CanonicalStateBuilder,
    collate_canonical_states,
    pack_compact_canonical_state,
    pack_static_canonical,
)
from eval.algorithm.cyopt_ga import CyoptEncoding  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from eval.sweep.canonical_pairformer_20261222.scripts.diag_v35_wgc_ood import _prep  # noqa: E402
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows  # noqa: E402
from mdp.cy_state_record import two_face_restrictions  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402

STUDY = REPO_ROOT / "eval" / "sweep" / "canonical_pairformer_20261222"


def _prep_local_h60(payload: tuple) -> bytes:
    row, qf_str = payload
    from core.cytools_config import configure_cytools

    configure_cytools(worker=True)
    p_idx = int(row["polytope_index"])
    evs = [json.loads(l) for l in Path(qf_str).read_text(encoding="utf-8").splitlines() if l.strip()][:501]
    groups = []
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [{**row, "frst_list": row["frst_list"][:2]}],
            include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:2]
        cfg = starts[0].configuration
        enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=1000)
        cb = enc.metadata["face_triangulations"]
        var_faces = [i for i, e in enumerate(cb) if len(e) > 1]
        base_rest = two_face_restrictions(cfg, starts[0].simplices)
        l2c = {frozenset(labels): i for i, (labels, _) in enumerate(base_rest)}
        pos_to_c = [l2c[frozenset(int(v) for t in cb[f][0] for v in t)] for f in var_faces]
        builder = CanonicalStateBuilder(max_polytopes=2, max_face_entries=100_000)
        st_inv = builder.get_static_from_configuration(cfg)

        def to_rest(dna):
            rest = list(base_rest)
            for pos, g in enumerate(dna):
                c_i = pos_to_c[pos]
                tris = tuple(tuple(int(v) for v in t) for t in cb[var_faces[pos]][g])
                rest[c_i] = (base_rest[c_i][0], tris)
            return tuple(rest)

        for g_idx in range(15):
            chunk = evs[1 + g_idx * 16 : 1 + (g_idx + 1) * 16]
            if len(chunk) < 10:
                continue
            prev_dnas = [tuple(e["dna"]) for e in evs[:1 + g_idx * 16]]
            chunk_dnas = [tuple(e["dna"]) for e in chunk]
            parent_dna = None
            for pd in reversed(prev_dnas):
                if sum(sum(a != b for a, b in zip(pd, cd)) == 1 for cd in chunk_dnas) >= 10:
                    parent_dna = pd
                    break
            if parent_dna is None:
                continue
            prest = to_rest(parent_dna)
            sibs, ys, sds = [], [], []
            for e, cd in zip(chunk, chunk_dnas):
                if sum(a != b for a, b in zip(parent_dna, cd)) != 1:
                    continue
                crest = to_rest(cd)
                sd = sum(len(set(a[1]) ^ set(b[1])) for a, b in zip(prest, crest))
                sibs.append(pack_compact_canonical_state(builder.build_from_restrictions(cfg, crest), p_idx))
                ys.append(float(e["objective"]))
                sds.append(float(sd))
            if len(sibs) >= 10:
                groups.append({"states": sibs, "ys": np.asarray(ys), "sds": np.asarray(sds)})

    buf = io.BytesIO()
    torch.save({"p_idx": p_idx, "static": pack_static_canonical(st_inv), "groups": groups}, buf)
    return buf.getvalue()


def load_m(p: Path, device: torch.device):
    ck = torch.load(p, map_location=device, weights_only=False)
    m = build_surrogate_from_config(ck["config"], device=device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = [
        ("V3_s0", load_m(STUDY / "checkpoints/wgc_r2_v3/r2_v3_s0.pt", device)),
        ("NoSize_s0", load_m(STUDY / "checkpoints/wgc_r2_no_sizes/r2_no_sizes_s0.pt", device)),
        ("MoriNS_s0", load_m(STUDY / "checkpoints/wgc_r2_mori_nosize/r2_mori_nosize_s0.pt", device)),
    ]

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx) as pool:
        # 1. Global OOD WGC h50 & h60
        for lbl, spath, qdir, n in [
            ("WGC h50 Global (10p)", STUDY / "data/h11_50_extra20.samples.jsonl",
             STUDY / "results/large_scale_wgc/wgc_h50_extra20_baselines/queries/face_mutation_befs", 10),
            ("WGC h60 Global (10p)", STUDY / "data/h11_60_favorable_p10.samples.jsonl",
             STUDY / "results/large_scale_wgc/wgc_h60_baselines/queries/face_mutation_befs", 10),
        ]:
            rows = load_cy_sample_rows(str(spath), max_rows=n)
            tasks = [(r, str(qdir / f"p{int(r['polytope_index'])}_s0.jsonl")) for r in rows]
            recs = [torch.load(io.BytesIO(b), map_location="cpu", weights_only=False) for b in pool.map(_prep, tasks)]
            out: dict[str, tuple[list[float], list[float]]] = {}
            for rec in recs:
                sm = {rec["p_idx"]: rec["static"]}
                st, ys = rec["states"], rec["ys"]
                b = collate_canonical_states(st, static_by_poly=sm).to(device)
                gids = torch.zeros(len(st), dtype=torch.long, device=device)
                k25 = max(1, len(ys) // 4)
                top_y = set(np.argsort(-ys)[:k25])
                with torch.no_grad():
                    for name, m in models:
                        if getattr(m, "use_group_centered_delta", False):
                            sc = m(b, group_ids=gids)[0].double().cpu().numpy()
                            out.setdefault(name, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                            out[name][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                        elif getattr(m, "use_extensive_node_head", False):
                            emb, h, _, _ = m.encode_backbone(b)
                            su = m.score_head(emb).squeeze(-1).double().cpu().numpy()
                            se = m.score_extensive_from_nodes(h, b.pt_mask).double().cpu().numpy()
                            for sub, sc in [(name, su + se), (f"{name}_glob", su), (f"{name}_ext", se)]:
                                out.setdefault(sub, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                                out[sub][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                        else:
                            sc = m(b)[0].double().cpu().numpy()
                            out.setdefault(name, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                            out[name][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
            print(f"\n=== {lbl} ===", flush=True)
            for name, (rhos, h25) in out.items():
                ra = np.asarray(rhos)
                print(
                    f"  {name:<18}: rho={ra.mean():+.3f} ± {ra.std(ddof=1)/math.sqrt(len(ra)):.3f} "
                    f"(min={ra.min():+.3f}, med={np.median(ra):+.3f}) | Top25%={100*np.mean(h25):.1f}%",
                    flush=True,
                )

        # 2. Local 1-face sibling pools on WGC h60 (all 10p in parallel!)
        rows60 = load_cy_sample_rows(str(STUDY / "data/h11_60_favorable_p10.samples.jsonl"), max_rows=10)
        tasks60 = [(r, str(STUDY / f"results/large_scale_wgc/wgc_h60_baselines/queries/face_mutation_befs/p{int(r['polytope_index'])}_s0.jsonl")) for r in rows60]
        lrecs = [torch.load(io.BytesIO(b), map_location="cpu", weights_only=False) for b in pool.map(_prep_local_h60, tasks60)]
        lout: dict[str, tuple[list[float], list[float]]] = {}
        for rec in lrecs:
            sm = {rec["p_idx"]: rec["static"]}
            for g in rec["groups"]:
                st, ys, sds = g["states"], g["ys"], g["sds"]
                b = collate_canonical_states(st, static_by_poly=sm).to(device)
                gids = torch.zeros(len(st), dtype=torch.long, device=device)
                with torch.no_grad():
                    for name, m in models:
                        if getattr(m, "use_group_centered_delta", False):
                            sc = m(b, group_ids=gids)[0].double().cpu().numpy()
                            lout.setdefault(name, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                            lout[name][1].append(float(spearmanr(sc, sds).statistic))
                        elif getattr(m, "use_extensive_node_head", False):
                            emb, h, _, _ = m.encode_backbone(b)
                            su = m.score_head(emb).squeeze(-1).double().cpu().numpy()
                            se = m.score_extensive_from_nodes(h, b.pt_mask).double().cpu().numpy()
                            for sub, sc in [(name, su + se), (f"{name}_glob", su), (f"{name}_ext", se)]:
                                lout.setdefault(sub, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                                lout[sub][1].append(float(spearmanr(sc, sds).statistic))
                        else:
                            sc = m(b)[0].double().cpu().numpy()
                            lout.setdefault(name, ([], []))[0].append(float(spearmanr(sc, ys).statistic))
                            lout[name][1].append(float(spearmanr(sc, sds).statistic))
        n_pools = len(lout["V3_s0"][0])
        print(f"\n=== WGC h60 LOCAL 1-FACE SIBLING POOLS (all 10p, {n_pools} pools) ===", flush=True)
        for name, (rhos, rsds) in lout.items():
            ra = np.asarray(rhos)
            print(
                f"  {name:<18}: local_rho={ra.mean():+.3f} ± {ra.std(ddof=1)/math.sqrt(len(ra)):.3f} | "
                f"rho_with_symdiff={np.mean(rsds):+.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
