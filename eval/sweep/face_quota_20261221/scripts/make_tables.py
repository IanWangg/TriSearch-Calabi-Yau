"""Build the tables and restrict the instance list to the three tested scales."""
import json
import shutil

import numpy as np

from collect_results import ROOT, REF, TASKS, key, paired_stats, read, write

OUT = ROOT / "results/supplement"
EXACT = ROOT.parent / "exact_score_20261221/results/supplement"
SCALES = ("30", "35", "50")


def prepare():
    for name in ("instances.csv", "representatives.csv"):
        subset = [r for r in read(REF/name) if r["h"] in SCALES]
        assert len(subset) == len({key(r) for r in subset}) == 90
        write(OUT/name, subset)
    instances = read(OUT/"instances.csv")
    source_ids = {r["source_id"] for r in instances}
    assert len(source_ids) == 45
    assert source_ids.isdisjoint(r["source_id"] for r in read(REF/"fit_splits.csv"))
    shutil.copyfile(REF/"fit_splits.csv", OUT/"fit_splits.csv")
    points = {key(r)[:2] for r in instances}
    starts = [r for r in map(json.loads, (REF/"starts.jsonl").open())
              if (r["h11"],r["polytope_index"]) in points]
    assert len(starts) == len(points) == len({(r["h11"],r["polytope_index"]) for r in starts})
    with (OUT/"starts.jsonl").open("w") as out:
        for r in starts:
            out.write(json.dumps(r,separators=(",",":"))+"\n")
    for r in subset:
        assert r["different_full_frst"] == r["identical_basis_generators_charges"] == "True"
        assert r["input_rays"] == r["decoded_rays"] and float(r["max_kappa_diff"]) == 0
    for name in ("log_volume", "log_axion"):
        print(name, max(abs(float(r["input_"+name])-float(r["decoded_"+name])) for r in subset))
    for name in ("volume_repeats.csv","volume_effects.csv","pools.csv"):
        shutil.copyfile(EXACT/name, OUT/name)
    shutil.copyfile(ROOT/"plots/quota_pool.csv", OUT/"quota_pool.csv")
    return instances


def tex_table(name, rows):
    # LaTeX closes the final row in the table that includes this fragment.
    rows[-1] = rows[-1].removesuffix(r" \\")
    (OUT/f"{name}_rows.tex").write_text("\n".join(rows)+"\n")


def instance_rows(instances):
    records = read(OUT/"per_start.csv")
    values = {(r["task"],*key(r),r["method"]): r for r in records}
    repeats = {(*key(r),r["method"],int(r["replicate"])): r for r in read(OUT/"volume_repeats.csv")}
    assert len(records) == len(values) == 480 and len(repeats) == 240
    table, data = [], []
    for meta in sorted(instances, key=key):
        h,p,i = key(meta)
        if i:
            continue
        fields = ("h","polytope_index","vertices","mutable_faces","sampled_faces")
        row = {name:meta[name] for name in fields}
        cells = list(row.values())
        for task in (*TASKS,"exact"):
            for q in (100,500 if task=="mori" else 1000):
                metric = f"u_{q}"
                if task == "exact":
                    obs = [] if h == 30 else [
                        float(repeats[h,p,i,"quota",seed][metric]) -
                        float(repeats[h,p,i,"exact_score",seed][metric])
                        for i in (0,1) for seed in (0,1)]
                else:
                    obs = [] if task not in meta["tasks"] else [
                        float(values[task,h,p,i,"quota"][metric]) -
                        float(values[task,h,p,i,"uniform"][metric]) for i in (0,1)]
                delta = np.mean(obs) if obs else ""
                row[f"{task}_{q}"] = delta
                cells.append(f"{delta:.3f}" if obs else "---")
        data.append(row)
        table.append(" & ".join(cells) + r" \\")
    assert len(table) == 45
    write(OUT/"per_instance.csv", data)
    tex_table("instance",table)
    return data


def interval(r):
    return "$" + rf"{float(r['mean']):+.3f}\ [{float(r['lower']):.3f},{float(r['upper']):.3f}]$"


def main_rows(data):
    estimates = {(r["task"],r["h"],int(r["queries"])):r for r in read(OUT/"estimates.csv")}
    main, pooled = [], []
    for task in TASKS:
        budget = 500 if task=="mori" else 1000
        for h in (*SCALES,"pooled"):
            fields = [task.title() if h=="30" else "", h, estimates[task,h,100]["n"]]
            for q in (100,budget):
                r = estimates[task,h,q]
                metric = f"{task}_{q}"
                ds = [a[metric] for a in data if a[metric]!="" and
                      (a["h"]==h or (h=="pooled" and (task=="mori" or a["h"]!="30")))]
                assert len(ds) == int(r["n"]) and abs(np.mean(ds)-float(r["mean"]))<1.e-10
                if h=="pooled":
                    tally = "/".join(r[c] for c in ("wins","ties","losses"))
                    pooled.append(" & ".join([task.title() if q==100 else "",f"{q:,}",interval(r),tally])+r" \\")
                else:
                    fields.extend([f"{float(r[k]):.3f}" for k in ("uniform","quota")])
                    fields.append(f"{float(r['mean']):+.3f}")
            if h!="pooled":
                main.append(" & ".join(fields)+r" \\")
        if task!="mori":
            main.append(r"\midrule")
            pooled.append(r"\midrule")
    tex_table("main",main)
    tex_table("pooled",pooled)


def matched_pools():
    """Compare selectors on the same scales with 128 proposals per expansion."""
    baseline = [r for r in read(REF/"per_start.csv") if r["method"] in ("top_16","random_pool")
                and (r["h"] in ("35","50") or (r["task"]=="mori" and r["h"]=="30"))]
    assert len(baseline)==360
    for row in baseline:
        row.pop("score_shuffle_seed", None)
    records = baseline+read(OUT/"per_start.csv")
    data = {(r["task"],*key(r),r["method"]):r for r in records}
    assert len(data)==len(records)
    rows, table = [], []
    for task in TASKS:
        points = sorted({key(r)[:2] for r in baseline if r["task"]==task})
        assert len(points)==30
        for name, control in [("Random Pool","random_pool"),("Top 16","top_16")]:
            fields = [task.title() if control=="random_pool" else "",name]
            for q in (100,500 if task=="mori" else 1000):
                def v(method):
                    return np.array([[float(data[task,h,p,i,method][f"u_{q}"])
                                      for i in (0,1)] for h,p in points])
                a,b=v("quota"),v(control)
                r = dict(task=task,control=control,queries=q,quota=a.mean(),reference=b.mean(),
                         **paired_stats((a-b).mean(axis=1)))
                fields.append(interval(r))
                rows.append(r)
            for h,p in points:
                for i in (0,1):
                    a,b = (data[task,h,p,i,m] for m in ("quota",control))
                    assert a["budget"]==b["budget"] and abs(float(a["u_0"])-float(b["u_0"]))<1e-8
            table.append(" & ".join(fields)+r" \\")
    write(OUT/"pool_controls.csv",baseline)
    write(OUT/"pool_effects.csv",rows)
    tex_table("pool",table)


if __name__ == "__main__":
    main_rows(instance_rows(prepare()))
    matched_pools()
