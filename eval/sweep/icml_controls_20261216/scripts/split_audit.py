"""Check sample identities, start hashes and the separation of the two h=50 sets."""
import hashlib
import itertools
import json
from pathlib import Path
from scipy.spatial import ConvexHull

from paired_search import METHODS, STUDY, VOLUME, MULTI, OBJECTIVES, rollout_path

ROOT = STUDY.parents[2]
DATA = ROOT / "data" / "cy"


def used_ids(parent, split):
    data = {}
    for f in (parent / "trajectories_r1").glob(f"{split}_h11_*.jsonl"):
        with f.open() as stream:
            for r in map(json.loads, stream):
                if r["generation_index"] == -1:
                    data.setdefault(r["h11"], set()).add(r["polytope_index"])
    return data


def main():
    report = dict(training={}, search={})
    all_test_ids = set()
    for h, n in [(30, 15), (35, 20), (50, 10)]:
        subset = "favorable_v1/test" if h == 30 else "favorable_large_v1/train"
        path = DATA / subset / f"h11_{h}.samples.jsonl"
        with path.open() as stream:
            rows = list(itertools.islice(map(json.loads, stream), n))
        assert len(rows) == n
        with rollout_path("volume", h, "dpp").open() as stream:
            initials = {(r["polytope_index"], r["start_index"]): r["init_lnV"]
                        for r in map(json.loads, stream) if r["algorithm"] == METHODS["dpp"]}
        starts = set()
        vertices = []
        for row in rows:
            assert row["h11"] == h and row["favorable"] and row["source_id"] not in all_test_ids
            all_test_ids.add(row["source_id"])
            v = len(ConvexHull(row["vertices"]).vertices)
            assert v == row["vertex_count"]
            vertices.append(v)
            for s, meta in enumerate(row["start_metadata"][:2]):
                starts.add(meta["two_face_hash"])
                assert abs(meta["kcup_log_volume"] - initials[row["polytope_index"], s]) < 1e-8
        assert len(starts) == 2 * n
        report["search"][h] = dict(samples=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    n=n, distinct_starts=len(starts), vertices=vertices)
    for task in OBJECTIVES:
        parent = VOLUME.parent / "data" if task == "volume" else MULTI.parent / "data" / OBJECTIVES[task]
        seen = set(all_test_ids)
        report["training"][task] = {}
        for split, expected in [("train", 300), ("dev", 59)]:
            ids = used_ids(parent, split)
            before = len(seen)
            for h, requested in sorted(ids.items()):
                subset = "favorable_v1" if h <= 20 else "favorable_25_30_v1"
                with (DATA / subset / split / f"h11_{h}.samples.jsonl").open() as stream:
                    for row in map(json.loads, stream):
                        if row["polytope_index"] in requested:
                            assert row["source_id"] not in seen
                            seen.add(row["source_id"])
                            requested.remove(row["polytope_index"])
                            if not requested:
                                break
                assert not requested
            assert len(seen) - before == expected
            report["training"][task][split] = expected
    # The older h=50 study predates source_id. Disjoint vertex counts exclude an overlap.
    setup = ROOT / "runs" / "face_mutation_20261104" / "setups"
    with (setup / "seed0_p10_s3" / "samples.jsonl").open() as stream:
        old = list(map(json.loads, stream))
    assert len(old) == 10
    for p, row in enumerate(old):
        assert row["h11"] == 50 and row == json.loads((setup / f"seed0_poly{p}_s3" / "samples.jsonl").read_text())
    offline = [len(ConvexHull(row["vertices"]).vertices) for row in old]
    assert set(offline).isdisjoint(report["search"][50]["vertices"])
    report["offline_h50_vertices"] = offline
    print("No shared source IDs across train, validation and search in any objective.")
    print("Vertices at h=50, offline", offline, "closed loop", report["search"][50]["vertices"])
    out = STUDY / "results" / "analysis"
    out.mkdir(exist_ok=True, parents=True)
    (out / "split_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
