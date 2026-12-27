"""Summarize all Step 2 paired closed-loop results (Volume h=50, WGC h=50, WGC h=60, s=0)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

STUDY = Path("eval/sweep/canonical_pairformer_20261222")
STEP2 = STUDY / "results/step2_v35"
ARCHIVED_CSV = Path("eval/sweep/face_quota_20261221/results/supplement/per_start.csv")
CKS = ("0", "50", "100", "250", "500")


def _load_jsonl_curves(path: Path, algo: str | None = None, start_index: int = 0) -> dict[int, dict[str, float]]:
    if not path.exists():
        return {}
    out: dict[int, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if algo is not None and r.get("algorithm") != algo:
            continue
        if int(r.get("start_index", 0)) != start_index:
            continue
        out[int(r["polytope_index"])] = {k: float(v) for k, v in r["curve_utility"].items()}
    return out


def _load_partial_from_queries(qdir: Path, start_index: int = 0) -> dict[int, dict[str, float]]:
    """Fallback loader when rollouts.jsonl is not yet flushed (reads per-polytope query traces)."""
    if not qdir.exists():
        return {}
    out: dict[int, dict[str, float]] = {}
    for qf in sorted(qdir.glob(f"p*_s{start_index}.jsonl")):
        p = int(qf.stem.split("_")[0][1:])
        evs = [json.loads(l) for l in qf.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not evs:
            continue
        # Only count completed 500-query runs (q=0..500 -> >=501 lines or last query_index>=500)
        last_q = int(evs[-1].get("query", evs[-1].get("query_index", len(evs) - 1)))
        if last_q < 500:
            continue
        best = -1e18
        curve: dict[str, float] = {}
        for ev in evs:
            q = int(ev.get("query", ev.get("query_index", 0)))
            u = float(ev.get("utility", ev.get("objective")))
            if u > best:
                best = u
            if str(q) in CKS:
                curve[str(q)] = best
        if all(k in curve for k in CKS):
            out[p] = curve
    return out


def _load_archived_vol_h50(method: str, start_index: int = 0) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if not ARCHIVED_CSV.exists():
        return out
    with ARCHIVED_CSV.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] == "volume" and int(row["h"]) == 50 and row["method"] == method and int(row["start_index"]) == start_index:
                out[int(row["polytope_index"])] = {k: float(row[f"u_{k}"]) for k in CKS}
    return out


def _fmt(vals: list[float]) -> str:
    a = np.asarray(vals, dtype=np.float64)
    se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
    return f"{a.mean():+.3f} ± {se:.3f}"


def _print_table(title: str, methods: list[tuple[str, dict[int, dict[str, float]]]], ref_name: str) -> None:
    # Find common polytopes across methods that have >= 1 entry
    non_empty = [(n, d) for n, d in methods if d]
    if not non_empty:
        print(f"\n=== {title}: NO DATA ===")
        return
    common = sorted(set.intersection(*(set(d.keys()) for _, d in non_empty)))
    print(f"\n=== {title} (n={len(common)} paired polytopes, s=0) ===")
    if not common:
        for n, d in non_empty:
            print(f"  {n}: {len(d)} polys ({sorted(d.keys())[:5]}...)")
        return
    # Verify exact u0 match
    u0s = {n: [d[p]["0"] for p in common] for n, d in non_empty}
    ref_u0 = u0s[non_empty[0][0]]
    max_u0_diff = max(
        max(abs(a - b) for a, b in zip(ref_u0, u0s[n]))
        for n, _ in non_empty
    )
    print(f"  u0 max mismatch across methods: {max_u0_diff:.2e}")
    hdr = f"  {'Method':<28} | {'@50':<15} | {'@100':<15} | {'@250':<15} | {'@500 (mean±SE)':<17} | {'med@500':>8} | {'Δ@500 vs ' + ref_name}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    ref_map = dict(non_empty).get(ref_name)
    ref_500 = np.asarray([ref_map[p]["500"] for p in common], dtype=np.float64) if ref_map else None
    for n, d in non_empty:
        v50 = [d[p]["50"] for p in common]
        v100 = [d[p]["100"] for p in common]
        v250 = [d[p]["250"] for p in common]
        v500 = np.asarray([d[p]["500"] for p in common], dtype=np.float64)
        if ref_500 is not None and n != ref_name:
            diff = v500 - ref_500
            dse = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
            w = int(np.sum(diff > 1e-9))
            t = int(np.sum(np.abs(diff) <= 1e-9))
            l = int(len(diff) - w - t)
            dstr = f"{diff.mean():+.3f} ± {dse:.3f} ({w}/{t}/{l})"
        else:
            dstr = "ref" if n == ref_name else "-"
        print(
            f"  {n:<28} | {_fmt(v50):<15} | {_fmt(v100):<15} | {_fmt(v250):<15} | "
            f"{_fmt(v500.tolist()):<17} | {np.median(v500):+8.3f} | {dstr}"
        )


def main() -> None:
    # 1. Volume h=50 (10p, s=0)
    vol_methods = [
        ("Old Uniform (1f)", _load_archived_vol_h50("uniform", 0)),
        ("New Uniform (MF+C)", _load_jsonl_curves(STEP2 / "volume_h50_uniform_mf/rollouts.jsonl", "uniform_mf_cross", 0)),
        ("Old CYJump (V3, 1f)", _load_jsonl_curves(STUDY / "results/closed_loop_v3/volume_h50/rollouts.jsonl", "v3_quota_r0", 0)),
        ("V3 + MF+C", _load_jsonl_curves(STEP2 / "volume_h50_v3_mf/rollouts.jsonl", "v3_mf_cross", 0)),
        ("V3 + MF+C + Online(emb)", _load_jsonl_curves(STEP2 / "volume_h50_v3_mf/rollouts.jsonl", "v3_mf_cross_emb", 0)),
    ]
    _print_table("Volume h=50 (10p)", vol_methods, "Old CYJump (V3, 1f)")

    # 2. WGC h=50 extra20 (20p, s=0)
    wgc50_b = STUDY / "results/large_scale_wgc/wgc_h50_extra20_baselines/rollouts.jsonl"
    wgc50_c = STUDY / "results/large_scale_wgc/wgc_h50_extra20_cyjump/rollouts.jsonl"
    wgc50_methods = [
        ("Old Uniform (1f)", _load_jsonl_curves(wgc50_b, "face_mutation_befs", 0)),
        ("New Uniform (MF+C)", _load_jsonl_curves(STEP2 / "wgc_h50_uniform_mf/rollouts.jsonl", "uniform_mf_cross", 0)),
        ("CYOpt", _load_jsonl_curves(wgc50_b, "cyopt_ga_cached", 0)),
        ("Old CYJump (V3, 1f)", _load_jsonl_curves(wgc50_c, "v3_r2_quota", 0)),
        ("V3.5 + MF+C", _load_jsonl_curves(STEP2 / "wgc_h50_v35_mf/rollouts.jsonl", "v35_mf_cross", 0)),
        ("V3.5 + MF+C + Online(emb)", _load_jsonl_curves(STEP2 / "wgc_h50_v35_mf/rollouts.jsonl", "v35_mf_cross_emb", 0)),
    ]
    _print_table("WGC h=50 extra20 (20p)", wgc50_methods, "Old CYJump (V3, 1f)")

    # 3. WGC h=60 (10p, s=0)
    wgc60_b = STUDY / "results/large_scale_wgc/wgc_h60_baselines/rollouts.jsonl"
    wgc60_c = STUDY / "results/large_scale_wgc/wgc_h60_cyjump/rollouts.jsonl"
    v3_mfc = _load_jsonl_curves(STEP2 / "wgc_h60_v3_mf_online/rollouts.jsonl", "v3_mf_cross", 0) or _load_partial_from_queries(
        STEP2 / "wgc_h60_v3_mf_online/queries/v3_mf_cross", 0
    )
    v3_mfc_ef = _load_jsonl_curves(STEP2 / "wgc_h60_v3_mf_online/rollouts.jsonl", "v3_mf_cross_online", 0) or _load_partial_from_queries(
        STEP2 / "wgc_h60_v3_mf_online/queries/v3_mf_cross_online", 0
    )
    v35_mfc = _load_jsonl_curves(STEP2 / "wgc_h60_v35_mf/rollouts.jsonl", "v35_mf_cross", 0) or _load_partial_from_queries(
        STEP2 / "wgc_h60_v35_mf/queries/v35_mf_cross", 0
    )
    v35_mfc_emb = _load_jsonl_curves(STEP2 / "wgc_h60_v35_mf/rollouts.jsonl", "v35_mf_cross_emb", 0) or _load_partial_from_queries(
        STEP2 / "wgc_h60_v35_mf/queries/v35_mf_cross_emb", 0
    )
    wgc60_methods = [
        ("Old Uniform (1f)", _load_jsonl_curves(wgc60_b, "face_mutation_befs", 0)),
        ("New Uniform (MF+C)", _load_jsonl_curves(STEP2 / "wgc_h60_uniform_mf/rollouts.jsonl", "uniform_mf_cross", 0)),
        ("CYOpt", _load_jsonl_curves(wgc60_b, "cyopt_ga_cached", 0)),
        ("Old CYJump (V3, 1f)", _load_jsonl_curves(wgc60_c, "v3_r2_quota", 0)),
        ("V3 + MF+C", v3_mfc),
        ("V3 + MF+C + Online(ef)", v3_mfc_ef),
        ("V3.5 + MF+C", v35_mfc),
        ("V3.5 + MF+C + Online(emb)", v35_mfc_emb),
    ]
    _print_table("WGC h=60 (10p)", wgc60_methods, "New Uniform (MF+C)")


if __name__ == "__main__":
    main()
