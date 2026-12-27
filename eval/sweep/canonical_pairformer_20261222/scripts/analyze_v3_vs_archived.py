"""Paired polytope-level analysis of V3 Face Quota vs archived V2 Face Quota and Uniform Jump."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

ARCHIVED_PER_START = Path("eval/sweep/face_quota_20261221/results/supplement/per_start.csv")
V3_ROOT = Path("eval/sweep/canonical_pairformer_20261222/results/closed_loop_v3")
CHECKPOINTS_BY_TASK = {
    "volume": ("0", "50", "100", "250", "500", "1000"),
    "axion": ("0", "50", "100", "250", "500", "1000"),
    "mori": ("0", "50", "100", "250", "500"),
}
POOLED_SCALES = {
    "volume": (35, 50),
    "axion": (35, 50),
    "mori": (30, 35, 50),
}


def load_archived() -> dict[tuple[str, int, int, int, str], dict]:
    out = {}
    with ARCHIVED_PER_START.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            k = (row["task"], int(row["h"]), int(row["polytope_index"]), int(row["start_index"]), row["method"])
            out[k] = row
    return out


def load_v3(task: str, h: int) -> dict[tuple[int, int], dict]:
    p = V3_ROOT / f"{task}_h{h}" / "rollouts.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["algorithm"] != "v3_quota_r0":
            continue
        out[(int(r["polytope_index"]), int(r["start_index"]))] = r
    return out


def summarize_cohort(
    task: str,
    scales: tuple[int, ...],
    arch: dict,
    v3_by_h: dict[int, dict],
    *,
    seed: int = 194,
    n_boot: int = 20000,
) -> dict | None:
    cks = CHECKPOINTS_BY_TASK[task]
    keys = []
    for h in scales:
        v3h = v3_by_h.get(h, {})
        for (p, s), rec in sorted(v3h.items()):
            if (task, h, p, s, "uniform") in arch and (task, h, p, s, "quota") in arch:
                # Verify exact initial state utility alignment
                u0_v3 = float(rec["curve_utility"]["0"])
                u0_ar = float(arch[(task, h, p, s, "quota")]["u_0"])
                if abs(u0_v3 - u0_ar) > 1e-4:
                    raise ValueError(f"Initial u0 mismatch for {task} h={h} p={p} s={s}: v3={u0_v3} vs arch={u0_ar}")
                keys.append((h, p, s))
    if not keys:
        return None

    polys = sorted({(h, p) for h, p, _ in keys})
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(polys), size=(n_boot, len(polys)))

    out = {"n_polytopes": len(polys), "n_starts": len(keys), "scales": list(scales), "checkpoints": {}, "timing": {}}
    for ck in cks:
        u_arr, v2_arr, v3_arr = [], [], []
        for h, p in polys:
            ps = [s for hh, pp, s in keys if hh == h and pp == p]
            u_arr.append(float(np.mean([float(arch[(task, h, p, s, "uniform")][f"u_{ck}"]) for s in ps])))
            v2_arr.append(float(np.mean([float(arch[(task, h, p, s, "quota")][f"u_{ck}"]) for s in ps])))
            v3_arr.append(float(np.mean([float(v3_by_h[h][(p, s)]["curve_utility"][ck]) for s in ps])))
        u_np = np.asarray(u_arr, dtype=np.float64)
        v2_np = np.asarray(v2_arr, dtype=np.float64)
        v3_np = np.asarray(v3_arr, dtype=np.float64)

        def _cmp(a: np.ndarray, b: np.ndarray) -> dict:
            d = a - b
            bm = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            pw = int(np.sum(d > 1e-9))
            pt = int(np.sum(np.abs(d) <= 1e-9))
            pl = int(len(d) - pw - pt)
            return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "poly_wtl": [pw, pt, pl]}

        out["checkpoints"][ck] = {
            "uniform": float(u_np.mean()),
            "v2_quota": float(v2_np.mean()),
            "v3_quota": float(v3_np.mean()),
            "v2_vs_uniform": _cmp(v2_np, u_np),
            "v3_vs_uniform": _cmp(v3_np, u_np),
            "v3_vs_v2": _cmp(v3_np, v2_np),
        }

    out["timing"] = {
        "uniform_wall_s": float(np.mean([float(arch[(task, h, p, s, "uniform")]["wall_sec"]) for h, p, s in keys])),
        "v2_wall_s": float(np.mean([float(arch[(task, h, p, s, "quota")]["wall_sec"]) for h, p, s in keys])),
        "v2_score_s": float(np.mean([float(arch[(task, h, p, s, "quota")]["score_sec"]) for h, p, s in keys])),
        "v3_wall_s": float(np.mean([float(v3_by_h[h][(p, s)]["wall_sec"]) for h, p, s in keys])),
        "v3_score_s": float(np.mean([float(v3_by_h[h][(p, s)]["score_sec"]) for h, p, s in keys])),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["volume", "axion", "mori"])
    ap.add_argument("--out-json", default="eval/sweep/canonical_pairformer_20261222/results/closed_loop_v3/summary_vs_archived.json")
    args = ap.parse_args()

    arch = load_archived()
    full = {}
    for ti, task in enumerate(args.tasks):
        v3_by_h = {h: load_v3(task, h) for h in (30, 35, 50)}
        t_out = {}
        for h in (30, 35, 50):
            blk = summarize_cohort(task, (h,), arch, v3_by_h, seed=194 + ti * 10 + h)
            if blk is not None:
                t_out[f"h{h}"] = blk
        p_scales = POOLED_SCALES[task]
        if all(len(v3_by_h[h]) > 0 for h in p_scales):
            t_out["pooled"] = summarize_cohort(task, p_scales, arch, v3_by_h, seed=294 + ti)
        full[task] = t_out

        print(f"\n================ {task.upper()} ================")
        for label, blk in t_out.items():
            print(f"\n--- {task} {label} (n_polys={blk['n_polytopes']}, n_starts={blk['n_starts']}) ---")
            print("| Queries | Uniform | V2 Quota | V3 Quota | V3 - Uniform [95% CI] (Poly W/T/L) | V3 - V2 [95% CI] (Poly W/T/L) |")
            print("|---:|---:|---:|---:|---|---|")
            for ck in CHECKPOINTS_BY_TASK[task]:
                if ck == "0":
                    continue
                c = blk["checkpoints"][ck]
                vu = c["v3_vs_uniform"]
                vv = c["v3_vs_v2"]
                print(
                    f"| {ck} | {c['uniform']:.4f} | {c['v2_quota']:.4f} | {c['v3_quota']:.4f} | "
                    f"{vu['mean']:+.4f} [{vu['ci95'][0]:+.4f}, {vu['ci95'][1]:+.4f}] ({vu['poly_wtl'][0]}/{vu['poly_wtl'][1]}/{vu['poly_wtl'][2]}) | "
                    f"{vv['mean']:+.4f} [{vv['ci95'][0]:+.4f}, {vv['ci95'][1]:+.4f}] ({vv['poly_wtl'][0]}/{vv['poly_wtl'][1]}/{vv['poly_wtl'][2]}) |"
                )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(full, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
