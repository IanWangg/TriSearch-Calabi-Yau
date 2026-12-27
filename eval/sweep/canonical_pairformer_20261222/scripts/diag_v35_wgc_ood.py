"""Diagnose V3 vs V3.5 (unary vs group-centered delta) zero-shot OOD ranking on WGC h=50 and h=60."""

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
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows  # noqa: E402
from mdp.cy_state_record import two_face_restrictions  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402

STUDY = REPO_ROOT / "eval" / "sweep" / "canonical_pairformer_20261222"


def _prep(payload: tuple) -> bytes:
    row, qf_str = payload
    from core.cytools_config import configure_cytools

    configure_cytools(worker=True)
    p_idx = int(row["polytope_index"])
    evs = [json.loads(l) for l in Path(qf_str).read_text(encoding="utf-8").splitlines() if l.strip()][:500]
    step = max(1, len(evs) // 100)
    evs = evs[::step][:100]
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
        states, ys, hams = [], [], []
        dna0 = tuple(int(x) for x in evs[0]["dna"])
        for e in evs:
            dna = tuple(int(x) for x in e["dna"])
            rest = list(base_rest)
            for pos, g in enumerate(dna):
                c_i = pos_to_c[pos]
                tris = tuple(tuple(int(v) for v in t) for t in cb[var_faces[pos]][g])
                rest[c_i] = (base_rest[c_i][0], tris)
            states.append(pack_compact_canonical_state(builder.build_from_restrictions(cfg, tuple(rest)), p_idx))
            ys.append(float(e["objective"]))
            hams.append(sum(a != b for a, b in zip(dna0, dna)))
    buf = io.BytesIO()
    torch.save({
        "p_idx": p_idx,
        "static": pack_static_canonical(st_inv),
        "states": states,
        "ys": np.asarray(ys),
        "hams": np.asarray(hams),
    }, buf)
    return buf.getvalue()


def _load_ens(d: Path, prefix: str, device: torch.device):
    ms = []
    for s in (0, 1, 2):
        ck = torch.load(d / f"{prefix}_s{s}.pt", map_location=device, weights_only=False)
        m = build_surrogate_from_config(ck["config"], device=device)
        m.load_state_dict(ck["model"])
        m.eval()
        ms.append(m)
    return ms


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    v3_ms = _load_ens(STUDY / "checkpoints/wgc_r2_v3", "r2_v3", device)
    v35_ms = _load_ens(STUDY / "checkpoints/wgc_r2_v35", "r2_v35", device)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=10, mp_context=ctx) as pool:
        for lbl, spath, qdir, n in [
            ("WGC h50 (10p)", STUDY / "data/h11_50_extra20.samples.jsonl",
             STUDY / "results/large_scale_wgc/wgc_h50_extra20_baselines/queries/face_mutation_befs", 10),
            ("WGC h60 (10p)", STUDY / "data/h11_60_favorable_p10.samples.jsonl",
             STUDY / "results/large_scale_wgc/wgc_h60_baselines/queries/face_mutation_befs", 10),
        ]:
            rows = load_cy_sample_rows(str(spath), max_rows=n)
            tasks = [(r, str(qdir / f"p{int(r['polytope_index'])}_s0.jsonl")) for r in rows]
            recs = [torch.load(io.BytesIO(b), map_location="cpu", weights_only=False) for b in pool.map(_prep, tasks)]
            res = {k: ([], [], [], []) for k in ("V3", "V35_full", "V35_unary", "V35_delta")}
            for rec in recs:
                sm = {rec["p_idx"]: rec["static"]}
                st = rec["states"]
                ys = rec["ys"]
                hams = rec["hams"]
                b = collate_canonical_states(st, static_by_poly=sm).to(device)
                gids = torch.zeros(len(st), dtype=torch.long, device=device)
                with torch.no_grad():
                    def avg_z(arrs):
                        zs = [(a - a.mean()) / max(a.std(), 1e-8) for a in arrs]
                        return np.mean(zs, axis=0)

                    s_v3 = avg_z([m(b)[0].double().cpu().numpy() for m in v3_ms])
                    su_l, sd_l, sf_l = [], [], []
                    u_stds, d_stds = [], []
                    for m in v35_ms:
                        emb, h, _, _ = m.encode_backbone(b)
                        su = m.score_head(emb).squeeze(-1).double().cpu().numpy()
                        sd = m.score_delta_from_nodes(h, b.pt_mask, group_ids=gids).double().cpu().numpy()
                        su_l.append(su)
                        sd_l.append(sd)
                        sf_l.append(su + sd)
                        u_stds.append(float(su.std()))
                        d_stds.append(float(sd.std()))
                    sc_map = {
                        "V3": s_v3,
                        "V35_full": avg_z(sf_l),
                        "V35_unary": avg_z(su_l),
                        "V35_delta": avg_z(sd_l),
                    }
                k25 = max(1, len(ys) // 4)
                top_y = set(np.argsort(-ys)[:k25])
                for k, sc in sc_map.items():
                    res[k][0].append(float(spearmanr(sc, ys).statistic))
                    res[k][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                    res[k][2].append(float(spearmanr(sc, hams).statistic))
                    res[k][3].append(float(np.mean(d_stds) / max(np.mean(u_stds), 1e-8)))
            print(f"\n=== {lbl} ===", flush=True)
            for k, (rhos, h25, rham, d_ratio) in res.items():
                ra = np.asarray(rhos)
                print(
                    f"  {k:<10}: rho={ra.mean():+.3f} ± {ra.std(ddof=1)/math.sqrt(len(ra)):.3f} "
                    f"(min={ra.min():+.3f}, med={np.median(ra):+.3f}) | Top25%={100*np.mean(h25):.1f}% | "
                    f"rho_ham={np.mean(rham):+.3f} | std_d/std_u={np.mean(d_ratio):.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
