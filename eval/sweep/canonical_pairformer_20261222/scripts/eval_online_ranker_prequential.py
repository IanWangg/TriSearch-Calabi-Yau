"""Fast prequential (strictly causal) offline validation of PriorAnchorOnlineRanker across all 4 tasks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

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
from eval.algorithm.online_ranker import PriorAnchorOnlineRanker  # noqa: E402
from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows  # noqa: E402
from mdp.cy_state_record import two_face_restrictions  # noqa: E402
from obj_common import make_reward_and_objective  # noqa: E402

STUDY = REPO_ROOT / "eval" / "sweep" / "canonical_pairformer_20261222"


def _prep_one_poly(payload: tuple) -> dict | None:
    row, qfile_str, objective_name, max_queries = payload
    from core.cytools_config import configure_cytools

    configure_cytools(worker=True)
    p_idx = int(row["polytope_index"])
    qf = Path(qfile_str)
    if not qf.exists():
        return None
    evs = [json.loads(l) for l in qf.read_text(encoding="utf-8").splitlines() if l.strip()][:max_queries]
    if len(evs) < 96:
        return None
    _, _, obj_spec = make_reward_and_objective(objective_name)
    to_u = obj_spec["raw_to_utility"]

    r_trim = {**row, "frst_list": row["frst_list"][:2]}
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [r_trim], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:2]
        if not starts:
            return None
        cfg = starts[0].configuration
        enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=1000)
        cb = enc.metadata["face_triangulations"]
        var_faces = [i for i, entries in enumerate(cb) if len(entries) > 1]
        base_rest = two_face_restrictions(cfg, starts[0].simplices)
        label_to_canon = {frozenset(labels): idx for idx, (labels, _tris) in enumerate(base_rest)}
        pos_to_canon = []
        for cb_idx in var_faces:
            tris0 = cb[cb_idx][0]
            pts = frozenset(int(v) for t in tris0 for v in t)
            pos_to_canon.append(label_to_canon[pts])

        builder = CanonicalStateBuilder(max_polytopes=2, max_face_entries=100_000)
        static_inv = builder.get_static_from_configuration(cfg)
        static_packed = pack_static_canonical(static_inv)

        compact_states = []
        dnas = []
        us = []
        for e in evs:
            dna = tuple(int(x) for x in e["dna"])
            rest = list(base_rest)
            for pos, gene in enumerate(dna):
                c_idx = pos_to_canon[pos]
                cb_idx = var_faces[pos]
                tris = tuple(tuple(int(v) for v in t) for t in cb[cb_idx][gene])
                rest[c_idx] = (base_rest[c_idx][0], tris)
            st_data = builder.build_from_restrictions(cfg, tuple(rest))
            compact_states.append(pack_compact_canonical_state(st_data, p_idx))
            dnas.append(dna)
            us.append(float(to_u(float(e["objective"]))))

    out_dict = {
        "poly_index": p_idx,
        "static": static_packed,
        "states": compact_states,
        "dnas": dnas,
        "utilities": np.asarray(us, dtype=np.float64),
    }
    buf = io.BytesIO()
    torch.save(out_dict, buf)
    return buf.getvalue()


def _score_poly_raw(scorer: SurrogateEnsembleScorer, poly_rec: dict, batch_size: int = 128):
    static_map = {poly_rec["poly_index"]: poly_rec["static"]}
    states = poly_rec["states"]
    n = len(states)
    per_m_scores = [[] for _ in scorer.models]
    per_m_embs = [[] for _ in scorer.models]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = collate_canonical_states(states[start:start + batch_size], static_by_poly=static_map).to(scorer.device)
            for mi, mdl in enumerate(scorer.models):
                sc, _, emb = mdl(batch)
                per_m_scores[mi].append(sc.double().cpu().numpy())
                vec = emb.double().cpu().numpy()
                norms = np.linalg.norm(vec, axis=1, keepdims=True)
                vec = np.where(norms > 1e-12, vec / np.maximum(norms, 1e-12), 0.0)
                per_m_embs[mi].append(vec)
    # Standardize each model across the polytope? No! Use raw scores directly (causal! zero future leakage!)
    # Averaging raw ensemble scores is strictly causal.
    raw_sc = np.mean([np.concatenate(parts) for parts in per_m_scores], axis=0)
    cat_emb = np.concatenate([np.concatenate(parts, axis=0) for parts in per_m_embs], axis=1)
    norms = np.linalg.norm(cat_emb, axis=1, keepdims=True)
    cat_emb = np.where(norms > 1e-12, cat_emb / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    return raw_sc, cat_emb


def _prequential_metrics(raw_sc, embs, dnas, us, ranker_cfg: dict, block: int = 32):
    """Strictly causal expanding-window evaluation: fit on [0:t], evaluate on [t:t+block]."""
    n = len(us)
    rhos_next, hit25_next = [], []
    betas = []
    # Also evaluate medium-horizon: fit on [0:128], evaluate on [128:min(n,500)]
    rho_long = float("nan")
    hit25_long = float("nan")

    for t in range(block, n - block + 1, block):
        rk = PriorAnchorOnlineRanker(**ranker_cfg)
        rk.observe_batch(raw_sc[:t], embs[:t], dnas[:t], us[:t])
        info = rk.fit()
        betas.append(info["beta"])
        pred = rk.predict(raw_sc[t:t + block], embs[t:t + block], dnas[t:t + block])
        y_fut = us[t:t + block]
        if np.std(pred) > 1e-12 and np.std(y_fut) > 1e-12:
            rhos_next.append(float(spearmanr(pred, y_fut).statistic))
            k25 = max(1, len(y_fut) // 4)
            hit25_next.append(len(set(np.argsort(-pred)[:k25]) & set(np.argsort(-y_fut)[:k25])) / k25)
        if t == 128 and n - t >= 64:
            pred_l = rk.predict(raw_sc[t:], embs[t:], dnas[t:])
            y_l = us[t:]
            if np.std(pred_l) > 1e-12 and np.std(y_l) > 1e-12:
                rho_long = float(spearmanr(pred_l, y_l).statistic)
                k25 = max(1, len(y_l) // 4)
                hit25_long = len(set(np.argsort(-pred_l)[:k25]) & set(np.argsort(-y_l)[:k25])) / k25
    return {
        "next_rho": float(np.mean(rhos_next)) if rhos_next else float("nan"),
        "next_hit25": float(np.mean(hit25_next)) if hit25_next else float("nan"),
        "long_rho": rho_long,
        "long_hit25": hit25_long,
        "mean_beta": float(np.mean(betas)) if betas else 1.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    benchmarks = [
        ("volume_h50_onpol", "max_kcup", "data/cy/favorable_large_v1/train/h11_50.samples.jsonl", 10,
         STUDY / "results/closed_loop_v3/volume_h50/queries/v3_quota_r0", STUDY / "checkpoints/volume_r2_v3"),
        ("axion_h50_onpol", "max_lightest_axion_f", "data/cy/favorable_large_v1/train/h11_50.samples.jsonl", 10,
         STUDY / "results/closed_loop_v3/axion_h50/queries/v3_quota_r0", STUDY / "checkpoints/axion_r2_v3"),
        ("mori_h50_onpol", "min_mori_cap", "data/cy/favorable_large_v1/train/h11_50.samples.jsonl", 10,
         STUDY / "results/closed_loop_v3/mori_h50/queries/v3_quota_r0", STUDY / "checkpoints/mori_r2_v3"),
        ("wgc_h50_onpol", "max_lightest_axion_wgc", str(STUDY / "data/h11_50_extra20.samples.jsonl"), 10,
         STUDY / "results/large_scale_wgc/wgc_h50_extra20_cyjump/queries/v3_r2_quota", STUDY / "checkpoints/wgc_r2_v3"),
        ("wgc_h50_unif", "max_lightest_axion_wgc", str(STUDY / "data/h11_50_extra20.samples.jsonl"), 10,
         STUDY / "results/large_scale_wgc/wgc_h50_extra20_baselines/queries/face_mutation_befs", STUDY / "checkpoints/wgc_r2_v3"),
        ("wgc_h60_onpol", "max_lightest_axion_wgc", str(STUDY / "data/h11_60_favorable_p10.samples.jsonl"), 10,
         STUDY / "results/large_scale_wgc/wgc_h60_cyjump/queries/v3_r2_quota", STUDY / "checkpoints/wgc_r2_v3"),
        ("wgc_h60_unif", "max_lightest_axion_wgc", str(STUDY / "data/h11_60_favorable_p10.samples.jsonl"), 10,
         STUDY / "results/large_scale_wgc/wgc_h60_baselines/queries/face_mutation_befs", STUDY / "checkpoints/wgc_r2_v3"),
    ]

    configs = [
        ("frozen", dict(mode="frozen")),
        ("emb_0.25", dict(mode="emb", lam_beta=0.05, lam_w=0.25)),
        ("emb_1.0", dict(mode="emb", lam_beta=0.05, lam_w=1.00)),
        ("face_0.5", dict(mode="face", lam_beta=0.05, lam_b=0.50)),
        ("ef_0.25_0.5", dict(mode="emb_face", lam_beta=0.05, lam_w=0.25, lam_b=0.50)),
        ("ef_1.0_1.0", dict(mode="emb_face", lam_beta=0.05, lam_w=1.00, lam_b=1.00)),
        ("ef_2.0_2.0", dict(mode="emb_face", lam_beta=0.05, lam_w=2.00, lam_b=2.00)),
    ]

    scorer_cache: dict[str, SurrogateEnsembleScorer] = {}
    all_out = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as pool:
        for bname, obj_name, spath, max_p, qdir, ckpt_dir in benchmarks:
            bt0 = time.perf_counter()
            rows = load_cy_sample_rows(spath, max_rows=max_p)
            payloads = [
                (r, str(Path(qdir) / f"p{int(r['polytope_index'])}_s0.jsonl"), obj_name, 500)
                for r in rows
            ]
            recs = [
                torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                for raw in pool.map(_prep_one_poly, payloads)
                if raw is not None
            ]
            ckey = str(ckpt_dir)
            if ckey not in scorer_cache:
                ckpts = [str(ckpt_dir / f"r2_v3_s{s}.pt") for s in (0, 1, 2)]
                scorer_cache[ckey] = SurrogateEnsembleScorer(ckpts, device=device)
            scorer = scorer_cache[ckey]

            scored = []
            for rec in recs:
                raw_sc, embs = _score_poly_raw(scorer, rec)
                scored.append((rec["poly_index"], raw_sc, embs, rec["dnas"], rec["utilities"]))

            print(f"\n=== {bname} (n={len(scored)} polys, prep+score={time.perf_counter()-bt0:.1f}s) ===", flush=True)
            print(f"{'Variant':<14} | {'Next32 rho':>15} | {'Next32 Hit25':>14} | {'Long(128+) rho':>16} | {'Long Hit25':>12} | {'beta':>6}", flush=True)
            print("-" * 92, flush=True)
            b_res = {}
            for cname, rcfg in configs:
                ms = [_prequential_metrics(sc, em, dn, us, rcfg) for _, sc, em, dn, us in scored]
                def _ms(key):
                    vals = np.array([m[key] for m in ms if math.isfinite(m[key])], dtype=float)
                    return float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
                nr, nr_se = _ms("next_rho")
                nh, nh_se = _ms("next_hit25")
                lr, lr_se = _ms("long_rho")
                lh, lh_se = _ms("long_hit25")
                mb = float(np.mean([m["mean_beta"] for m in ms]))
                b_res[cname] = {
                    "next_rho": [nr, nr_se], "next_hit25": [nh, nh_se],
                    "long_rho": [lr, lr_se], "long_hit25": [lh, lh_se], "mean_beta": mb,
                }
                print(
                    f"{cname:<14} | {nr:+.3f} ± {nr_se:.3f} | {100*nh:5.1f} ± {100*nh_se:4.1f}% | "
                    f"{lr:+.3f} ± {lr_se:.3f}  | {100*lh:5.1f} ± {100*lh_se:4.1f}% | {mb:5.2f}",
                    flush=True,
                )
            all_out[bname] = b_res

    out_path = STUDY / "results/large_scale_wgc/online_ranker_prequential.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE in {time.perf_counter()-t0:.1f}s] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
