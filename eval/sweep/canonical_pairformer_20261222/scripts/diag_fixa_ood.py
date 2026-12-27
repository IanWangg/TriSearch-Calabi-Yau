"""Diagnose Fix A models (V3 vs V3.5 vs V3_Mori_NoSize vs V3.5b) on zero-shot OOD benchmarks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import io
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

from core.canonical_two_face_geometry import collate_canonical_states  # noqa: E402
from eval.sweep.canonical_pairformer_20261222.scripts.diag_v35_wgc_ood import _prep  # noqa: E402
from mdp.cy_rollout import load_cy_sample_rows  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402

STUDY = REPO_ROOT / "eval" / "sweep" / "canonical_pairformer_20261222"


def load_m(p: Path, device: torch.device):
    ck = torch.load(p, map_location=device, weights_only=False)
    m = build_surrogate_from_config(ck["config"], device=device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def eval_wgc(device: torch.device) -> None:
    specs = [
        ("V3_s0", STUDY / "checkpoints/wgc_r2_v3/r2_v3_s0.pt"),
        ("V35_s0", STUDY / "checkpoints/wgc_r2_v35/r2_v35_s0.pt"),
        ("MoriNS_s0", STUDY / "checkpoints/wgc_r2_mori_nosize/r2_mori_nosize_s0.pt"),
        ("V35b_s0", STUDY / "checkpoints/wgc_r2_v35b/r2_v35b_s0.pt"),
    ]
    models = [(n, load_m(p, device)) for n, p in specs if p.exists()]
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
            out: dict[str, tuple[list[float], list[float], list[float]]] = {}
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
                            emb, h, _, _ = m.encode_backbone(b)
                            su = m.score_head(emb).squeeze(-1).double().cpu().numpy()
                            sd = m.score_delta_from_nodes(h, b.pt_mask, group_ids=gids).double().cpu().numpy()
                            sf = su + sd
                            ratio = float(sd.std() / max(su.std(), 1e-8))
                            for sub, sc in [(name, sf), (f"{name}_unary", su), (f"{name}_delta", sd)]:
                                out.setdefault(sub, ([], [], []))[0].append(float(spearmanr(sc, ys).statistic))
                                out[sub][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                                out[sub][2].append(ratio)
                        else:
                            sc = m(b)[0].double().cpu().numpy()
                            out.setdefault(name, ([], [], []))[0].append(float(spearmanr(sc, ys).statistic))
                            out[name][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                            out[name][2].append(0.0)
            print(f"\n=== {lbl} (single seed s0) ===", flush=True)
            for name, (rhos, h25, rat) in out.items():
                ra = np.asarray(rhos)
                print(
                    f"  {name:<16}: rho={ra.mean():+.3f} ± {ra.std(ddof=1)/math.sqrt(len(ra)):.3f} "
                    f"(min={ra.min():+.3f}, med={np.median(ra):+.3f}) | Top25%={100*np.mean(h25):.1f}% | "
                    f"std_d/std_u={np.mean(rat):.2f}",
                    flush=True,
                )


def eval_volume_h50(device: torch.device) -> None:
    specs = [
        ("V3_s0", STUDY / "checkpoints/volume_r2_v3/r2_v3_s0.pt"),
        ("V35_s0", STUDY / "checkpoints/volume_r2_v35/r2_v35_s0.pt"),
        ("MoriNS_s0", STUDY / "checkpoints/volume_r2_mori_nosize/r2_mori_nosize_s0.pt"),
        ("V35b_s0", STUDY / "checkpoints/volume_r2_v35b/r2_v35b_s0.pt"),
    ]
    models = [(n, load_m(p, device)) for n, p in specs if p.exists()]
    out: dict[str, tuple[list[float], list[float], list[float]]] = {}
    for p in sorted(glob.glob(str(STUDY / "cache/h11_50_v3/poly*.pt"))):
        d = torch.load(p, map_location="cpu", weights_only=False)
        st_all = d["states"]
        pids = [int(i) for i in d["pool_ids"]]
        # Subsample 512 deterministically per polytope for fast exact ranking check
        step = max(1, len(pids) // 512)
        pids_sub = pids[::step][:512]
        st = [st_all[i] for i in pids_sub]
        ys = np.asarray(d["pool_lnV"], dtype=np.float64)[::step][:512]
        pid = int(st[0]["poly_id"])
        sm = {pid: d["static"]}
        k25 = max(1, len(ys) // 4)
        top_y = set(np.argsort(-ys)[:k25])
        with torch.no_grad():
            for name, m in models:
                if getattr(m, "use_group_centered_delta", False):
                    su_l, h_l = [], []
                    for i in range(0, len(st), 128):
                        b = collate_canonical_states(st[i:i + 128], static_by_poly=sm).to(device)
                        emb, h, _, _ = m.encode_backbone(b)
                        su_l.append(m.score_head(emb).squeeze(-1).double().cpu().numpy())
                        h_l.append(h.cpu())
                    h_all = torch.cat(h_l, dim=0)
                    h_mean = h_all.mean(dim=0, keepdim=True).to(device)
                    m_pts = h_all.size(1)
                    sd_l = []
                    for i in range(0, len(st), 128):
                        hs = h_all[i:i + 128].to(device)
                        pm = torch.ones((hs.size(0), m_pts), dtype=torch.bool, device=device)
                        sd_l.append(m.score_delta_from_nodes(hs, pm, ref_mean=h_mean).double().cpu().numpy())
                    su = np.concatenate(su_l)
                    sd = np.concatenate(sd_l)
                    sf = su + sd
                    ratio = float(sd.std() / max(su.std(), 1e-8))
                    for sub, sc in [(name, sf), (f"{name}_unary", su), (f"{name}_delta", sd)]:
                        out.setdefault(sub, ([], [], []))[0].append(float(spearmanr(sc, ys).statistic))
                        out[sub][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                        out[sub][2].append(ratio)
                else:
                    sc_l = []
                    for i in range(0, len(st), 128):
                        b = collate_canonical_states(st[i:i + 128], static_by_poly=sm).to(device)
                        sc_l.append(m(b)[0].double().cpu().numpy())
                    sc = np.concatenate(sc_l)
                    out.setdefault(name, ([], [], []))[0].append(float(spearmanr(sc, ys).statistic))
                    out[name][1].append(len(set(np.argsort(-sc)[:k25]) & top_y) / k25)
                    out[name][2].append(0.0)
    print("\n=== Volume h50 OOD (10p, 512/poly, single seed s0) ===", flush=True)
    for name, (rhos, h25, rat) in out.items():
        ra = np.asarray(rhos)
        print(
            f"  {name:<16}: rho={ra.mean():+.3f} ± {ra.std(ddof=1)/math.sqrt(len(ra)):.3f} "
            f"(min={ra.min():+.3f}, med={np.median(ra):+.3f}) | Top25%={100*np.mean(h25):.1f}% | "
            f"std_d/std_u={np.mean(rat):.2f}",
            flush=True,
        )


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eval_wgc(device)
    eval_volume_h50(device)


if __name__ == "__main__":
    main()
