"""Multi-method paired bootstrap analysis for WGC closed-loop search benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


CHECKPOINTS = ("0", "50", "100", "250", "500", "1000")


def load_rows(paths: list[Path], *, tag_h11: int | None = None) -> list[dict]:
    rows = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if tag_h11 is not None and "h11" not in r:
                r["h11"] = tag_h11
            rows.append(r)
    return rows


def analyze_group(
    rows: list[dict],
    methods: list[str],
    ref_method: str,
    *,
    seed: int = 194,
    n_boot: int = 20000,
) -> dict:
    by_algo: dict[str, dict[tuple[int, int, int], dict]] = {}
    for r in rows:
        key = (int(r.get("h11", 0)), int(r["polytope_index"]), int(r["start_index"]))
        by_algo.setdefault(r["algorithm"], {})[key] = r

    present = [m for m in methods if m in by_algo]
    if ref_method not in by_algo:
        raise ValueError(f"Reference method {ref_method!r} missing. Found: {sorted(by_algo.keys())}")

    common = sorted(set.intersection(*(set(by_algo[m].keys()) for m in present)))
    polys = sorted({(h, p) for h, p, _ in common})
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(polys), size=(n_boot, len(polys)))

    out = {
        "n_polytopes": len(polys),
        "n_starts": len(common),
        "methods": present,
        "ref_method": ref_method,
        "checkpoints": {},
        "timing": {},
    }

    for ck in CHECKPOINTS:
        per_m_poly = {}
        for m in present:
            vals = []
            for hp in polys:
                ps = [k for k in common if (k[0], k[1]) == hp]
                vals.append(float(np.mean([by_algo[m][k]["curve_utility"][ck] for k in ps])))
            per_m_poly[m] = np.asarray(vals, dtype=np.float64)

        ck_block = {}
        ref_arr = per_m_poly[ref_method]
        for m in present:
            arr = per_m_poly[m]
            d_arr = arr - ref_arr
            bmeans = d_arr[boot_idx].mean(axis=1)
            lo, hi = np.percentile(bmeans, [2.5, 97.5])
            pw = int(np.sum(d_arr > 1e-9))
            pt = int(np.sum(np.abs(d_arr) <= 1e-9))
            pl = int(len(d_arr) - pw - pt)

            s_diffs = np.array([
                by_algo[m][k]["curve_utility"][ck] - by_algo[ref_method][k]["curve_utility"][ck]
                for k in common
            ], dtype=np.float64)
            sw = int(np.sum(s_diffs > 1e-9))
            st = int(np.sum(np.abs(s_diffs) <= 1e-9))
            sl = int(len(s_diffs) - sw - st)

            ck_block[m] = {
                "mean": float(arr.mean()),
                "diff_vs_ref": float(d_arr.mean()),
                "diff_ci95": [float(lo), float(hi)],
                "poly_wtl_vs_ref": [pw, pt, pl],
                "start_wtl_vs_ref": [sw, st, sl],
            }
        out["checkpoints"][ck] = ck_block

    for m in present:
        recs = [by_algo[m][k] for k in common]
        out["timing"][m] = {
            "wall_mean_s": float(np.mean([r["wall_sec"] for r in recs])),
            "score_mean_s": float(np.mean([r["score_sec"] for r in recs])),
            "unique_faces_mean": float(np.mean([
                r["mean_unique_faces_per_gen"] for r in recs if r.get("mean_unique_faces_per_gen") is not None
            ])) if any(r.get("mean_unique_faces_per_gen") is not None for r in recs) else None,
        }
    return out


def print_table(label: str, block: dict) -> None:
    print(f"\n=== {label} (n_polys={block['n_polytopes']}, n_starts={block['n_starts']}, ref={block['ref_method']}) ===")
    for ck in ("100", "250", "500", "1000"):
        print(f"\n-- Query Budget B={ck} --")
        print("| Method | Mean ln(fS) | Delta vs Ref [95% CI] | Poly W/T/L | Start W/T/L |")
        print("|---|---:|---|---:|---:|")
        for m in block["methods"]:
            c = block["checkpoints"][ck][m]
            ci = c["diff_ci95"]
            pw, pt, pl = c["poly_wtl_vs_ref"]
            sw, st, sl = c["start_wtl_vs_ref"]
            print(
                f"| {m} | {c['mean']:.4f} | {c['diff_vs_ref']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{pw}/{pt}/{pl} | {sw}/{st}/{sl} |"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h35-rollouts", nargs="+", default=[])
    ap.add_argument("--h50-rollouts", nargs="+", default=[])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ref", default="face_mutation_befs")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out = {}
    rows_all = []
    if args.h35_rollouts:
        r35 = load_rows([Path(p) for p in args.h35_rollouts], tag_h11=35)
        out["h35"] = analyze_group(r35, args.methods, args.ref, seed=194)
        print_table("OOD h11=35", out["h35"])
        rows_all.extend(r35)
    if args.h50_rollouts:
        r50 = load_rows([Path(p) for p in args.h50_rollouts], tag_h11=50)
        out["h50"] = analyze_group(r50, args.methods, args.ref, seed=195)
        print_table("OOD h11=50", out["h50"])
        rows_all.extend(r50)
    if args.h35_rollouts and args.h50_rollouts:
        out["h35_plus_h50"] = analyze_group(rows_all, args.methods, args.ref, seed=196)
        print_table("Combined OOD h11=35+50", out["h35_plus_h50"])

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
