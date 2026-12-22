"""Collect the pre-specified paired panel. No objective calls or model inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from eval.config import derive_seed

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "icml_revision_20261220" / "results"
VOLUME = ROOT.parent / "zero_shot_prior_20261124" / "results"
REF = OLD / "supplement"
sys.path.insert(0,str(ROOT.parent / "icml_controls_20261216/scripts"))
from paired_search import paired_stats

TASKS = ("volume", "axion", "mori")
OBJECTIVES = {"axion": "max_lightest_axion_f", "mori": "min_mori_cap"}
SOURCES = ROOT.parent / "icml_controls_20261216/results/analysis/sources.csv"
CHECKPOINTS = (0,50,100,250,500,1000)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(r):
    return int(r["h"]),int(r["polytope_index"]),int(r["start_index"])


def trace_checks(folder, r, task, budget, instance, curve):
    p,i = r["polytope_index"],r["start_index"]
    path = folder/"queries"/r["algorithm"]/f"p{p}_s{i}.jsonl"
    assert r["codebook_sha256"] == instance["reconstructed_codebook_sha256"]
    rows = list(map(json.loads,path.open()))
    assert len(rows) == len({tuple(o["dna"]) for o in rows}) == budget + 1
    assert rows[0]["state_sha256"] == instance["state_key_sha256"]
    best = -math.inf
    for j,o in enumerate(rows):
        assert o["query"] == j and o["version"] == 1
        value = o["objective"]
        if task == "mori":
            assert value >= 0 and int(value)==value
            u = -value
        elif task == "axion":
            u = value  # The original objective already returns ln(f_min / M_Pl).
        else:
            u = math.log(value)
        assert math.isfinite(u)
        best=max(best,u)
        if str(j) in curve:
            assert best==curve[str(j)]
    return path


def verify_controls(task, budget, controls, timing):
    """Check the published Uniform Jump rows against their original rollouts."""
    seen = set()
    for source in read(SOURCES):
        if source["task"] != task or source["method"] != "uniform":
            continue
        raw = (ROOT.parents[2] / source["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
        for run in map(json.loads, raw.splitlines()):
            if run["algorithm"] != "face_mutation_befs":
                continue
            k = int(source["h"]), run["polytope_index"], run["start_index"]
            assert k not in seen
            seen.add(k)
            assert run["objective_queries"] == budget and run["budget_overshoot"] == 0
            assert run["termination_reason"] == "budget_exhausted"
            if task in OBJECTIVES:
                assert run["objective"] == OBJECTIVES[task]
            curve = run["curve" if task == "volume" else "curve_utility"]
            assert run["seed"] == int(controls[k]["seed"])
            assert run["wall_sec"] == float(timing[k]["wall_sec"])
            assert all(curve[str(q)] == float(controls[k][f"u_{q}"]) for q in CHECKPOINTS if q <= budget)
    assert seen == set(controls) == set(timing)


def collect(task):
    instances = {key(r):r for r in read(REF/"instances.csv") if int(r["h"]) in (30,35,50)
                 and (task!="mori" or "mori" in r["tasks"])}
    budget = 500 if task=="mori" else 1000
    controls = {key(r):r for r in read(REF/"per_start.csv") if r["task"]==task and r["method"]=="uniform" and key(r) in instances}
    timing = {key(r):r for r in read(REF/"timing.csv") if r["task"]==task and r["method"]=="uniform" and key(r) in instances}
    verify_controls(task, budget, controls, timing)
    panel, hashes = {}, []
    for h in (30,35,50):
        if task=="volume":
            src = VOLUME/"concern1_test_h30" if h==30 else OLD/f"h{h}"
            wanted = {"r2_face_strat_c1" if h==30 else "quota_r0":"quota"}
        else:
            src = ROOT/f"results/{task}_h{h}"
            wanted = {"quota_r0":"quota"}
        for run in map(json.loads,(src/"rollouts.jsonl").open()):
            if run["algorithm"] not in wanted:
                continue
            method = wanted[run["algorithm"]]
            p,i = run["polytope_index"],run["start_index"]
            k = (h,p,i)
            assert k in instances and (k,method) not in panel
            assert run["objective_queries"]==budget and run["budget_overshoot"]==0
            assert run["termination_reason"]=="budget_exhausted"
            seed_key = "r2_dpp_map"
            if task=="volume" and h==30:
                seed_key="r2_face_strat_c1"
            assert run["seed"] == derive_seed(0,"rollout",seed_key,p,i)
            curve=run["curve" if task=="volume" else "curve_utility"]
            assert sorted(map(int,curve))==[q for q in CHECKPOINTS if q<=budget]
            assert curve[str(budget)]==run["best_lnV" if task=="volume" else "best_utility"]
            if task in OBJECTIVES:
                assert run["objective"] == OBJECTIVES[task]
                assert (run["init_raw"] if task == "axion" else -run["init_raw"]) == curve["0"]
            if task!="volume" or h!=30:
                path=trace_checks(src,run,task,budget,instances[k],curve)
                if task!="volume":
                    hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n")
            panel[k,method] = (run["seed"],curve,run["wall_sec"],run["score_sec"])
    rows=[]
    assert len(instances)==(60 if task=="mori" else 90)
    for k in sorted(instances):
        h,p,i=k
        r=controls[k]
        assert int(r["seed"])==derive_seed(0,"rollout","face_mutation_befs",p,i)
        curve = {str(q):float(r[f"u_{q}"]) for q in CHECKPOINTS if q<=budget}
        assert float(timing[k]["utility"])==curve[str(budget)]
        panel[k,"uniform"]=(int(r["seed"]),curve,float(timing[k]["wall_sec"]),0.)
        for method in ("uniform","quota"):
            seed,curve,wall,scoring=panel[k,method]
            assert math.isclose(curve["0"],panel[k,"uniform"][1]["0"],rel_tol=0,abs_tol=1e-8)
            vals=[curve[str(q)] for q in CHECKPOINTS if q<=budget]
            assert np.isfinite(vals).all() and vals==sorted(vals)
            assert 0<=scoring<=wall and wall>0
            rows.append(dict(task=task,h=h,polytope_index=p,start_index=i,method=method,
                             seed=seed,budget=budget,shared=int(instances[k]["shared_figures_5_to_7"]),
                             wall_sec=wall,score_sec=scoring,
                             **{f"u_{q}":curve.get(str(q),"") for q in CHECKPOINTS}))
    return rows,hashes


def summarize(panel):
    data={(r["task"],*key(r),r["method"]):r for r in panel}
    assert len(data)==len(panel)
    output=[]
    for task in sorted({k[0] for k in data}):
        for scale in (30,35,50,"pooled"):
            points=sorted({(h,p) for t,h,p,i,m in data if t==task and
                           (h==scale or (scale=="pooled" and (h>30 or task=="mori")))})
            budget=500 if task=="mori" else 1000
            if scale=="pooled":
                assert len(points)==30
            for q in CHECKPOINTS:
                if q>budget:
                    continue
                def values(method):
                    return np.array([np.mean([float(data[task,h,p,i,method][f"u_{q}"])
                                              for i in (0,1)]) for h,p in points])
                a,b=values("quota"),values("uniform")
                output.append(dict(task=task,h=scale,queries=q,quota=a.mean(),uniform=b.mean(),**paired_stats(a-b)))
                if q in (100,budget) and scale=="pooled":
                    r=output[-1]
                    print(task,q,"%.4f [%.4f, %.4f]"%(r["mean"],r["lower"],r["upper"]),r["wins"],r["ties"],r["losses"])
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"supplement")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    panel,hashes=[],[]
    for task in args.tasks:
        r,files=collect(task)
        panel.extend(r)
        hashes.extend(files)
    write(args.output/"per_start.csv",panel)
    write(args.output/"estimates.csv",summarize(panel))
    if set(args.tasks)==set(TASKS) and args.output==ROOT/"results"/"supplement":
        assert len(panel)==480 and len(hashes)==150
        (ROOT/"results/trajectories.sha256").write_text("".join(sorted(hashes)))
