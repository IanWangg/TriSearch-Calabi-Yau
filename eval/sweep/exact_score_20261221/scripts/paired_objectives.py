"""Verify Exact Score against the original Axion and Mori Face Quota searches."""
import argparse
from hashlib import sha256
import json

import numpy as np

from eval.sweep.exact_score_20261221.scripts.check import ROOT, check_search
from eval.config import derive_seed

from eval.sweep.face_quota_20261221.scripts.collect_results import (
    CHECKPOINTS, OBJECTIVES, key, paired_stats, read, write,
)

QUOTA = ROOT.parent / "face_quota_20261221"

OUT = ROOT / "results/supplement"
PANEL = QUOTA / "results/supplement"
MANIFEST = ROOT / "results/axion_mori.sha256"


def compare_run(task, h, run, control, primary, folder, reference):
    """Check initial state, search stream, all charges and first-pool overlap."""
    budget = 500 if task == "mori" else 1000
    p, i = run["polytope_index"], run["start_index"]
    assert run["algorithm"] == "exact_score_r0" and control["algorithm"] == "quota_r0"
    assert run["objective"] == control["objective"] == OBJECTIVES[task]
    assert run["seed"] == control["seed"] == int(primary["seed"])
    assert run["codebook_sha256"] == control["codebook_sha256"]
    assert run["init_raw"] == control["init_raw"]
    assert int(primary["budget"]) == control["objective_queries"] == budget
    assert 0 <= run["score_sec"] <= run["wall_sec"] and run["wall_sec"] > 0
    path = folder / f"queries/exact_score_r0/p{p}_s{i}.jsonl"
    blob = path.read_bytes()
    exact = list(map(json.loads, blob.splitlines()))
    check_search(run, exact, budget=budget, minimize=task == "mori")
    expansions = run["exact_expansions"]
    n = expansions[0]["evaluated"]
    assert 0 < n == expansions[0]["feasible"] <= 128
    with (reference / f"queries/quota_r0/p{p}_s{i}.jsonl").open() as stream:
        assert json.loads(next(stream)) == exact[0]
        batch = [json.loads(next(stream)) for _ in range(min(n, 16))]
    pool = {tuple(r["dna"]): r for r in exact[1:n+1]}
    for r in batch:
        match = pool[tuple(r["dna"])]
        assert (r["objective"], r["state_sha256"]) == (match["objective"], match["state_sha256"])
    sign = -1 if task == "mori" else 1
    gap = max(sign * r["objective"] for r in pool.values()) - max(sign * r["objective"] for r in batch)
    assert gap >= 0
    record = dict(task=task, h=h, polytope_index=p, start_index=i, method="exact_score",
                  seed=run["seed"], budget=budget, shared=int(primary["shared"]),
                  wall_sec=run["wall_sec"], score_sec=run["score_sec"],
                  **{f"u_{q}": run["curve_utility"].get(str(q), "") for q in CHECKPOINTS},
                  first_feasible=n, first_selected=len(batch), first_gap=gap,
                  pools_at_100=sum(x["before"] < 100 for x in expansions),
                  pools=len(expansions), quota_pools=control["expansions"],
                  proposals=sum(x["proposals"] for x in expansions),
                  admitted=sum(len(x["retained_queries"]) for x in expansions))
    return record, f"{sha256(blob).hexdigest()}  {path.relative_to(ROOT)}\n"


def verify(primary, partial=False):
    records, hashes = {}, []
    for task in OBJECTIVES:
        for h in (30, 35, 50):
            name = f"{task}_h{h}"
            reference = QUOTA / "results" / name
            folder = ROOT / "results" / name
            spec, = json.loads((ROOT / f"configs/{name}.json").read_text())
            base, = json.loads((QUOTA / f"configs/{name}.json").read_text())
            assert spec["kind"] == "exact_score" and base["kind"] == "surrogate"
            for field in ("rollout_seed_name", "pool_size", "mutations_per_parent", "selection_rule", "face_cap"):
                assert spec[field] == base[field]
            controls = {(r["polytope_index"], r["start_index"]): r
                        for r in map(json.loads, (reference / "rollouts.jsonl").open())}
            paths = set()
            for run in map(json.loads, (folder / "rollouts.jsonl").open()):
                p, i = run["polytope_index"], run["start_index"]
                k = task, h, p, i
                assert k not in records
                assert run["seed"] == derive_seed(0, "rollout", spec["rollout_seed_name"], p, i)
                record, digest = compare_run(task, h, run, controls[p, i], primary[k], folder, reference)
                records[k] = record
                hashes.append(digest)
                paths.add(f"p{p}_s{i}.jsonl")
            if not partial:
                assert len(paths) == len(controls)
                assert paths == {p.name for p in (folder / "queries/exact_score_r0").iterdir()}
            print(name, len(paths), "/", len(controls), "checked")
    if not partial:
        assert len(records) == 150 and set(records) == set(primary)
    return records, "".join(sorted(hashes))


def summarize(records, primary):
    results = []
    for task in OBJECTIVES:
        for h in (30, 35, 50, "pooled"):
            polys = sorted({(scale, p) for t, scale, p, i in records
                            if t == task and (scale == h or (h == "pooled" and (task == "mori" or scale > 30)))})
            if h == "pooled":
                assert len(polys) == 30
            for q in CHECKPOINTS:
                if task == "mori" and q > 500:
                    continue
                def averages(data):
                    return np.array([np.mean([float(data[task, scale, p, i][f"u_{q}"]) for i in (0, 1)])
                                     for scale, p in polys])
                a, b = averages(primary), averages(records)
                results.append(dict(task=task, h=h, queries=q, quota=a.mean(), exact_score=b.mean(),
                                    **paired_stats(a-b)))
                if q == 0:
                    np.testing.assert_array_equal(a, b)
                if h == "pooled" and q in (100, 500 if task == "mori" else 1000):
                    r = results[-1]
                    print(task, q, f"{r['mean']:+.4f} [{r['lower']:.4f}, {r['upper']:.4f}]",
                          r["wins"], r["ties"], r["losses"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true", help="Check finished runs without writing files")
    mode.add_argument("--prepare", action="store_true", help="Write checksums for the complete new release")
    args = parser.parse_args()
    primary = {(r["task"], *key(r)): r for r in read(PANEL / "per_start.csv")
               if r["method"] == "quota" and r["task"] in OBJECTIVES}
    records, hashes = verify(primary, args.partial)
    if args.partial:
        return
    if args.prepare:
        MANIFEST.write_text(hashes)
    assert MANIFEST.read_text() == hashes
    effects = summarize(records, primary)
    write(OUT / "exact_runs.csv", [records[k] for k in sorted(records)])
    write(OUT / "exact_effects.csv", effects)


if __name__ == "__main__":
    main()
