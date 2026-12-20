"""Verify the published raw traces against the rollouts and paired volume panel."""
import csv
import hashlib
import json

from solutions import ROOT, extract


def check():
    results = ROOT / "results"
    with (results / "supplement/volume_repeats.csv").open() as stream:
        panel = {
            (int(r["h"]), int(r["polytope_index"]), int(r["start_index"]),
             f"{r['method']}_r{r['replicate']}"): r
            for r in csv.DictReader(stream)
        }
    assert len(panel) == 600
    lines = (results / "trajectories.sha256").read_text().splitlines()
    hashes = {ROOT / path: digest for digest, path in (row.split("  ", 1) for row in lines)}
    assert len(hashes) == len(lines) == 600
    seen = set()
    records = []
    for group, h, expected in [("h35", 35, 280), ("legacy35", 35, 120), ("h50", 50, 200)]:
        folder = results / group
        with (folder / "rollouts.jsonl").open() as stream:
            runs = list(map(json.loads, stream))
        assert len(runs) == expected
        paths = set()
        for run in runs:
            p, i, arm = run["polytope_index"], run["start_index"], run["algorithm"]
            key = h, p, i, arm
            assert key not in seen, key
            seen.add(key)
            path = folder / "queries" / arm / f"p{p}_s{i}.jsonl"
            paths.add(path)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path], path
            row = panel[key]
            assert int(row["rollout_seed"]) == run["seed"], key
            for q in (0, 50, 100, 250, 500, 1000):
                assert float(row[f"u_{q}"]) == run["curve"][str(q)], (key, q)
        assert paths == set((folder / "queries").rglob("*.jsonl"))
        # Recompute all checkpoints from raw objectives, checking the initial
        # state, query numbers, distinct tuples, budgets and archived replays.
        records.extend(extract(h, group=group))
        print(f"{group} verified {len(paths)} trajectories")
    assert seen == set(panel)

    with (results / "supplement/solution_audit.csv").open() as stream:
        audit = list(csv.DictReader(stream))
    for field, expected in [("winning", 600), ("retry", 450)]:
        keys = ("h", "polytope_index", "start_index", "arm", "query", "state_sha256")
        raw = {tuple(str(r[k]) for k in keys) for r in records if r[field]}
        published = {tuple(r[k] for k in keys) for r in audit if r[field] == "True"}
        assert len(raw) == expected and raw == published, field
    print("Verified 600 trajectories with 600,000 fresh queries, 600 winners and 450 rescaled solves.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the verification checks.")
    check()
