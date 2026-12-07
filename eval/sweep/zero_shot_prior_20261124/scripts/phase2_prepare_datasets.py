"""Generate strictly disjoint h11=25 and h11=30 train/dev datasets under data/cy/favorable_25_30_v1/.

Excludes ALL polytopes from favorable_v1, favorable_large_v1, and B1 h11=50 setup using
convex-hull vertex keys and source_ids. Caches the [25, 30] h12 index separately inside
data/cy/favorable_25_30_v1/h12_index_cache/ so the global [35,40,45,50] index is untouched.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import ConvexHull

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import check_ram_cushion  # noqa: E402
from core.cytools_config import configure_cytools  # noqa: E402
from data.cy.generate_diverse_starts import _worker as starts_worker, summarize as summarize_starts  # noqa: E402
from data.cy.select_polytopes import (  # noqa: E402
    HF_REPO_ID, HF_REVISION, _read_row_groups, assign_splits, build_h12_index,
    candidate_rows, permuted_candidates, row_group_of, vertex_key, vertex_count_distribution,
)

OUT_DIR = REPO_ROOT / "data" / "cy" / "favorable_25_30_v1"

EXCLUSION_FILES = [
    REPO_ROOT / "data/cy/favorable_v1/train/polytopes_h11_15.jsonl",
    REPO_ROOT / "data/cy/favorable_v1/train/polytopes_h11_20.jsonl",
    REPO_ROOT / "data/cy/favorable_v1/dev/polytopes_h11_15.jsonl",
    REPO_ROOT / "data/cy/favorable_v1/dev/polytopes_h11_20.jsonl",
    REPO_ROOT / "data/cy/favorable_v1/test/polytopes_h11_25.jsonl",
    REPO_ROOT / "data/cy/favorable_v1/test/polytopes_h11_30.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/train/polytopes_h11_35.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/train/polytopes_h11_40.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/train/polytopes_h11_45.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/train/polytopes_h11_50.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/dev/polytopes_h11_35.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/dev/polytopes_h11_40.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/dev/polytopes_h11_45.jsonl",
    REPO_ROOT / "data/cy/favorable_large_v1/dev/polytopes_h11_50.jsonl",
    REPO_ROOT / "runs/face_mutation_20261104/setups/seed0_p10_s3/setup.json",
]


def hull_key(vertices) -> tuple[tuple[int, ...], ...]:
    pts = np.asarray(vertices, dtype=np.int64)
    corners = ConvexHull(pts.astype(float)).vertices
    return tuple(sorted(tuple(int(c) for c in pts[i]) for i in corners))


def load_exclusions() -> tuple[frozenset, frozenset, list[dict]]:
    keys, ids, report = set(), set(), []
    for path in EXCLUSION_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Missing exclusion source: {path}")
        if path.suffix == ".json":
            items = [{"vertices": s["vertices"]} for s in json.loads(path.read_text())["metadata"]["polytope_specs"]]
        else:
            items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for item in items:
            keys.add(hull_key(item["vertices"]))
            if item.get("source_id"):
                ids.add(item["source_id"])
        report.append({"path": str(path), "polytopes": len(items)})
    return frozenset(keys), frozenset(ids), report


def select_disjoint_bucket(
    index: dict, h11: int, needed: int, *, seed: int, exclude_first: int,
    excluded_keys: frozenset, excluded_ids: frozenset, seen_keys: set,
) -> tuple[list[dict], dict]:
    from cytools import Polytope

    order = permuted_candidates(candidate_rows(index, h11, exclude_first=exclude_first), seed=seed, h11=h11)
    accepted = []
    rejected = {"h11_mismatch": 0, "not_favorable": 0, "duplicate": 0, "excluded": 0}
    pos = 0
    while len(accepted) < needed:
        if pos >= len(order):
            raise ValueError(f"Exhausted candidates for h11={h11}; got {len(accepted)}/{needed}.")
        batch = order[pos:pos + max(24, int((needed - len(accepted)) * 1.4))]
        pos += len(batch)
        wanted: dict[tuple[str, int], list[int]] = {}
        for name, row in batch:
            wanted.setdefault((name, row_group_of(index, name, row)[0]), []).append(row)
        t0 = time.time()
        records = _read_row_groups(index, wanted, HF_REVISION, threads=4)
        for name, row in batch:
            if len(accepted) >= needed:
                break
            rec = records[(name, row)]
            sid = f"{HF_REVISION}:{name}:{row}"
            if sid in excluded_ids:
                rejected["excluded"] += 1
                continue
            hk = hull_key(rec["vertices"])
            if hk in excluded_keys:
                rejected["excluded"] += 1
                continue
            vk = vertex_key(rec["vertices"])
            if vk in seen_keys:
                rejected["duplicate"] += 1
                continue
            poly = Polytope(rec["vertices"])
            if int(poly.h11(lattice="N")) != h11:
                rejected["h11_mismatch"] += 1
                continue
            if not poly.is_favorable(lattice="N"):
                rejected["not_favorable"] += 1
                continue
            seen_keys.add(vk)
            accepted.append({
                "source_id": sid, "source_file": name, "source_row": row,
                "h11": h11, "favorable": True, "vertices": rec["vertices"],
                "vertex_count": int(rec["vertex_count"]), "source_point_count": int(rec["point_count"]),
                "num_points_not_interior_to_facets": int(len(poly.points_not_interior_to_facets())),
            })
        print(f"[select h11={h11}] {len(accepted)}/{needed} after {pos} candidates ({time.time()-t0:.1f}s)", flush=True)
    return accepted, {"candidates_examined": pos, "rejected": rejected, "eligible_rows": len(order)}


def _starts_worker_no_fair(item):
    import data.cy.generate_diverse_starts as gds
    check_ram_cushion(36.0, label="starts_worker")
    gds._fair_pool = lambda *a, **k: {"fair_status": "skipped"}
    gds._enumerate_ntfe = lambda *a, **k: {
        "n_2face_triangs": None, "ntfe_complete": False,
        "ntfe_count": None, "ntfe_skipped": "disabled_for_ram_safety",
    }
    return starts_worker(item)


def generate_starts_for_file(poly_path: Path, out_path: Path, *, mode: str, starts: int,
                             min_starts: int, workers: int, seed: int) -> dict:
    if out_path.exists() and out_path.stat().st_size > 0 and out_path.with_suffix(".summary.json").exists():
        print(f"[SKIP EXISTING] {out_path}", flush=True)
        return json.loads(out_path.with_suffix(".summary.json").read_text(encoding="utf-8"))
    check_ram_cushion(36.0, label=f"before starts {out_path.name}")
    specs = [json.loads(line) for line in poly_path.read_text().splitlines() if line.strip()]
    params = {
        "mode": mode, "starts": starts, "min_starts": min_starts, "seed": seed,
        "fast_pool": 20, "fair_pool": 10, "fair_timeout": 60.0,
        "walks": 20, "walk_min": 10, "walk_max": 30, "walk_time_limit": 60.0,
        "ntfe_time_limit": 10.0,
        "ntfe_upper_bound_limit": 0 if mode == "train" else 0,
    }
    t0 = time.time()
    results = []
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for res in pool.imap_unordered(_starts_worker_no_fair, [(s, params) for s in specs]):
            results.append(res)
            status = "ok" if "row" in res else res.get("dropped", res.get("error"))
            if len(results) % 10 == 0 or "row" not in res:
                print(f"[{out_path.name} {len(results)}/{len(specs)}] poly={res['polytope_index']} {status}", flush=True)
    results.sort(key=lambda r: r["polytope_index"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for res in results:
            if "row" in res:
                handle.write(json.dumps(res["row"]) + "\n")
    summary = {"params": params, "wall_seconds": time.time() - t0, **summarize_starts(results)}
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[DONE {out_path.name}] kept={summary['polytopes_kept']}/{summary['polytopes_in']} "
          f"starts={summary['starts_total']} ({summary['wall_seconds']:.1f}s)", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--skip-select", action="store_true")
    args = parser.parse_args()

    configure_cytools()
    check_ram_cushion(34.0, label="phase2_prepare_datasets start")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index_path = OUT_DIR / "h12_index_cache" / f"h12_index_{HF_REVISION[:12]}.json"

    if not args.skip_select:
        index = build_h12_index([25, 30], revision=HF_REVISION, index_path=index_path)
        excluded_keys, excluded_ids, excl_report = load_exclusions()
        seen_keys = set()
        manifest = {
            "repo_id": HF_REPO_ID, "revision": HF_REVISION, "seed": args.seed,
            "exclusions": {"sources": excl_report, "hull_keys": len(excluded_keys), "source_ids": len(excluded_ids)},
            "buckets": {}, "created_at": datetime.now(timezone.utc).isoformat(),
        }
        next_index = 10000  # Avoid polytope_index collisions with favorable_v1
        for h11 in (25, 30):
            accepted, stats = select_disjoint_bucket(
                index, h11, 120, seed=args.seed, exclude_first=2000,
                excluded_keys=excluded_keys, excluded_ids=excluded_ids, seen_keys=seen_keys,
            )
            stats["exclusion_check"] = {
                "accepted": len(accepted),
                "matching_hull_key": sum(hull_key(r["vertices"]) in excluded_keys for r in accepted),
                "matching_source_id": sum(r["source_id"] in excluded_ids for r in accepted),
            }
            assert stats["exclusion_check"]["matching_hull_key"] == 0
            assert stats["exclusion_check"]["matching_source_id"] == 0
            for split, rows in assign_splits(accepted, [("train", 100), ("dev", 20)], seed=args.seed, h11=h11).items():
                for row in rows:
                    row.update(polytope_index=next_index, split=split)
                    next_index += 1
                p = OUT_DIR / split / f"polytopes_h11_{h11}.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                stats.setdefault("outputs", {})[split] = {"path": str(p.relative_to(OUT_DIR)), "count": len(rows)}
            stats["vertex_count_of_selected"] = dict(sorted(
                {str(v): sum(r["vertex_count"] == v for r in accepted) for v in {r["vertex_count"] for r in accepted}}.items(),
                key=lambda x: int(x[0]),
            ))
            stats["h12_rows_per_vertex_file"] = vertex_count_distribution(index, h11)
            manifest["buckets"][str(h11)] = stats
        (OUT_DIR / "selection_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    for h11 in (25, 30):
        generate_starts_for_file(
            OUT_DIR / "train" / f"polytopes_h11_{h11}.jsonl",
            OUT_DIR / "train" / f"h11_{h11}.samples.jsonl",
            mode="train", starts=4, min_starts=3, workers=args.workers, seed=0,
        )
        generate_starts_for_file(
            OUT_DIR / "dev" / f"polytopes_h11_{h11}.jsonl",
            OUT_DIR / "dev" / f"h11_{h11}.samples.jsonl",
            mode="eval", starts=2, min_starts=2, workers=args.workers, seed=0,
        )


if __name__ == "__main__":
    main()
