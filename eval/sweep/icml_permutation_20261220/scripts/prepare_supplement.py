"""Export the exact benchmark inputs and paired outcomes; fail on an incomplete test set."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from eval.config import derive_seed

ROOT = Path(__file__).resolve().parents[4]
STUDY = Path(__file__).resolve().parents[1]
CONTROLS = STUDY.parent / "icml_controls_20261216"
DATA = CONTROLS / "results/analysis"
sys.path.insert(0, str(CONTROLS / "scripts"))
from paired_search import METHODS, MULTI, OBJECTIVES, VOLUME, paired_stats, read_curve  # noqa: E402
from split_audit import used_ids  # noqa: E402

SPLITS = {25: (4060, 15), 30: (4090, 15), 35: (0, 20), 50: (225, 10)}
METHODS_MAIN = ("dpp", "random_pool", "uniform", "cached", "top_16")
ARMS = ("aligned_scores", "permuted_scores")
POINTS = (0, 50, 100, 250, 500, 1000)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    assert data, path
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def samples(out):
    rows, sources = {}, set()
    audited = json.loads((DATA / "split_audit.json").read_text())["search"]
    walks = []
    for h, (first, n) in SPLITS.items():
        split = "favorable_v1/test" if h <= 30 else "favorable_large_v1/train"
        file = ROOT / "data/cy" / split / f"h11_{h}.samples.jsonl"
        if h > 25:
            assert sha(file) == audited[str(h)]["sha256"]
        with file.open() as stream:
            selection = list(itertools.islice(map(json.loads, stream), n))
        assert [r["polytope_index"] for r in selection] == list(range(first, first+n))
        for r in selection:
            p = r["polytope_index"]
            assert r["h11"] == h and r["favorable"] and r["source_id"] not in sources
            sources.add(r["source_id"])
            for key in ("frst_list", "start_metadata"):
                r[key] = r[key][:2]
                assert len(r[key]) == 2
            assert len({m["two_face_hash"] for m in r["start_metadata"]}) == 2
            for s, m in enumerate(r["start_metadata"]):
                assert r["frst_list"][s]["frst_index"] == s
                assert m["seed"] == derive_seed(derive_seed(0, "starts", p), m["sampler"])
                if m["sampler"] != "fast":
                    assert m["sampler"] == "walk"
                    walks.append((h, p, s))
            rows[h, p] = r
    assert walks == [(35, 9, 1), (50, 227, 1)]
    assert len(rows) == 60
    (out / "starts.jsonl").write_text("".join(json.dumps(row, separators=(",", ":"))+"\n" for row in rows.values()))
    return rows


def check_splits(out, rows):
    """Check each source identifier against the fitted and validation sets including auxiliary Mori."""
    records = []
    for task, objective in OBJECTIVES.items():
        parent = VOLUME.parent / "data" if task == "volume" else MULTI.parent / "data" / objective
        seen = {r["source_id"] for r in rows.values()}
        for split, n in (("train", 300), ("dev", 59)):
            ids = used_ids(parent, split)
            assert sum(map(len, ids.values())) == n
            for h, requested in sorted(ids.items()):
                folder = "favorable_v1" if h <= 20 else "favorable_25_30_v1"
                with (ROOT / "data/cy" / folder / split / f"h11_{h}.samples.jsonl").open() as stream:
                    for row in map(json.loads, stream):
                        p = row["polytope_index"]
                        if p not in requested:
                            continue
                        assert row["source_id"] not in seen
                        seen.add(row["source_id"])
                        records.append(dict(task=task, split=split, h=h, polytope_index=p,
                                            source_id=row["source_id"]))
                        requested.remove(p)
                        if not requested:
                            break
                assert not requested
    assert len(records) == 3 * 359
    write(out / "fit_splits.csv", records)


def check_geometry(out, rows):
    manifest, pairs = [], []
    for (h, p), row in rows.items():
        rec = json.loads((STUDY / f"results/representatives/h{h}_p{p}.json").read_text())
        assert (rec["h"], rec["polytope_index"]) == (h, p)
        assert rec["face_seed"] == derive_seed(0, "cyopt_encoding", p)
        assert len(rec["face_counts"]) == len(rec["face_sizes"])
        for s, meta in enumerate(row["start_metadata"]):
            x = rec["starts"][s]
            assert x["start"] == s and x["identical_basis_generators_charges"]
            assert abs(meta["kcup_log_volume"] - x["input_log_volume"]) < 1e-8
            tasks = "mori" if h == 25 else ("volume axion mori" if p < SPLITS[h][0]+10 else "volume axion")
            manifest.append(dict(
                h=h, polytope_index=p, start_index=s, tasks=tasks, shared_figures_5_to_7=int(tasks=="volume axion mori"),
                source_id=row["source_id"], vertices=row["vertex_count"], sampler=meta["sampler"],
                sampler_seed=meta["seed"], two_face_hash=meta["two_face_hash"],
                state_key_sha256=hashlib.sha256(x["state_key"].encode()).hexdigest(),
                face_list_seed=rec["face_seed"], mutable_faces=sum(k > 1 for k in rec["face_sizes"]),
                sampled_faces=sum(k > 12 for k in rec["face_counts"]), max_face_points=max(rec["face_counts"]),
                reconstructed_codebook_sha256=rec["codebook_sha256"]))
            pairs.append(dict(h=h, polytope_index=p, start_index=s,
                              **{k: v for k, v in x.items() if k not in ("state_key", "start", "dna")}))
    assert len(manifest) == len(pairs) == 120
    write(out / "instances.csv", manifest)
    write(out / "representatives.csv", pairs)
    for group in (pairs[30:], pairs[:30]):
        print("Representatives", len(group), sum(x["different_full_frst"] for x in group),
              "max kappa", max(x["max_kappa_diff"] for x in group))
        for key in ("log_volume", "log_axion", "rays"):
            print(key, max(abs(x["input_"+key]-x["decoded_"+key]) for x in group))


def collect(rows, original_only):
    runs = {}
    def add(task, h, method, row, seed_name=None):
        p, s = row["polytope_index"], row["start_index"]
        key = (task, h, p, s, method)
        assert (h, p) in rows and s in (0, 1) and key not in runs, key
        B = 500 if task == "mori" and h != 25 else 1000
        rec = row if seed_name is None else {**row, "algorithm": seed_name}
        values = read_curve(rec, task, B)
        if task == "volume":
            assert abs(values[0]-rows[h, p]["start_metadata"][s]["kcup_log_volume"]) < 1e-8
        runs[key] = dict(task=task, h=h, polytope_index=p, start_index=s, method=method,
                         seed=row["seed"], budget=B, **{"u_"+str(q):values.get(q, "") for q in POINTS},
                         score_shuffle_seed=derive_seed(row["seed"], "score_permutation")
                         if method=="permuted_scores" else "")
    for src in read(DATA / "sources.csv"):
        path = ROOT / src["path"]
        assert sha(path) == src["sha256"]
        with path.open() as f:
            selected = [r for r in map(json.loads, f) if r["algorithm"] == src["algorithm"]]
        assert len(selected) == int(src["starts"])
        for r in selected:
            add(src["task"], int(src["h"]), src["method"], r)
    assert len(runs) == 1410
    aux = MULTI / "min_mori_cap/eval_test_h25/rollouts.jsonl"
    aux_names = {METHODS[k]: k for k in ("dpp", "uniform", "cached")}
    with aux.open() as f:
        for r in map(json.loads, f):
            if r["algorithm"] in aux_names:
                add("mori", 25, aux_names[r["algorithm"]], r)
    assert len(runs) == 1500
    if not original_only:
        for h in (35, 50):
            for arm in ARMS:
                spec, = json.loads((STUDY / f"configs/{arm}.json").read_text())
                path = STUDY / f"results/volume_h{h}_{arm}/rollouts.jsonl"
                with path.open() as f:
                    entries = list(map(json.loads, f))
                assert len(entries) == SPLITS[h][1]*2
                for r in entries:
                    assert r["algorithm"] == spec["name"] and spec["rollout_seed_name"] == METHODS["dpp"]
                    add("volume", h, arm, r, spec["rollout_seed_name"])
        assert len(runs) == 1620
    return runs


def paired_table(out, rows, runs, original_only):
    data, panels = [], []
    for (h, p), row in rows.items():
        tasks = ["mori"] if h == 25 else ["volume","axion"] + (["mori"] if p < SPLITS[h][0]+10 else [])
        for task in tasks:
            methods = list(METHODS_MAIN if h!=25 else ("dpp", "cached", "uniform"))
            if task == "volume" and h in (35, 50) and not original_only:
                methods += list(ARMS)
            trials = {m: [runs[task,h,p,s,m] for s in (0,1)] for m in methods}
            for m in methods:
                assert all(abs(trials[m][s]["u_0"] - trials["dpp"][s]["u_0"]) < 1e-8 for s in (0,1))
                if m in ARMS:
                    assert all(trials[m][s]["seed"] == trials["dpp"][s]["seed"] for s in (0,1))
            B = trials["dpp"][0]["budget"]
            for q in POINTS:
                if q > B:
                    continue
                vals = {m: np.mean([r[f"u_{q}"] for r in runs_m]) for m, runs_m in trials.items()}
                paired = dict(task=task, h=h, polytope_index=p, queries=q, starts=2)
                for m in METHODS_MAIN+ARMS:
                    paired[m] = vals.get(m, "")
                for m in METHODS_MAIN[1:]:
                    paired["gain_over_"+m] = vals["dpp"] - vals[m] if m in vals else ""
                paired["aligned_minus_permuted"] = vals[ARMS[0]] - vals[ARMS[1]] if ARMS[0] in vals else ""
                data.append(paired)
                if q==B:
                    panels.append(paired)
    assert len(panels)==135
    write(out / "per_start.csv", [runs[k] for k in sorted(runs)])
    write(out / "per_instance.csv", data)
    additional = [r for r in panels if r["task"]=="volume" and r["h"]==35 and r["polytope_index"]>=10]
    print("Other ten volume h35 vs Uniform", paired_stats([r["gain_over_uniform"] for r in additional]))
    if not original_only:
        summary = []
        for scale in (35, 50, "pooled"):
            for q in (100, 500, 1000):
                sample = [r for r in data if r["task"]=="volume" and r["h"] in (35,50)
                          and (scale=="pooled" or r["h"]==scale) and r["queries"]==q]
                assert len(sample)==(30 if scale=="pooled" else SPLITS[scale][1])
                for left, right in [ARMS, ("dpp","permuted_scores"), ("dpp","aligned_scores"),
                                    ("permuted_scores","random_pool")]:
                    differences = [r[left]-r[right] for r in sample]
                    stats = paired_stats(differences)
                    summary.append(dict(scale=scale, queries=q, left=left, right=right,
                                        left_mean=np.mean([r[left] for r in sample]),
                                        right_mean=np.mean([r[right] for r in sample]), **stats))
                    if left == "aligned_scores":
                        print(scale, q, stats)
        write(out / "permutation.csv", summary)
    return panels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--skip-geometry", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inputs = samples(args.out_dir)
    check_splits(args.out_dir, inputs)
    if not args.skip_geometry:
        check_geometry(args.out_dir, inputs)
    paired_table(args.out_dir, inputs, collect(inputs, args.original_only), args.original_only)
