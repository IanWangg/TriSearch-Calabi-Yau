"""Paired volume comparison with auditable query and arithmetic sensitivity."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/"icml_revision_20261220/results/supplement"
OUT=ROOT/"results/supplement"
sys.path.insert(0,str(ROOT.parent/"icml_controls_20261216/scripts"))
from paired_search import paired_stats


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(name,rows):
    with (OUT/name).open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(row):
    return int(row["h"]),int(row["polytope_index"]),int(row["start_index"])


def report():
    by_key = {}
    for r in read(OLD/"volume_repeats.csv"):
        if r["method"]=="quota":
            k=(*key(r),"quota",int(r["replicate"]))
            by_key[k]=(int(r["rollout_seed"]),{q:float(v) for q,v in r.items() if q.startswith("u_")})
    pool_stats=[]
    for h in (35,50):
        for r in map(json.loads,(ROOT/f"results/h{h}/rollouts.jsonl").open()):
            p,i,j=r["polytope_index"],r["start_index"],int(r["algorithm"][-1])
            k=(h,p,i,"exact_score",j)
            assert k not in by_key
            assert (r["seed"],r["curve"]["0"])==(by_key[h,p,i,"quota",j][0],by_key[h,p,i,"quota",j][1]["u_0"])
            by_key[k]=(r["seed"],{"u_"+q:v for q,v in r["curve"].items()})
            ex=r["expansions"]
            # Both arms start from the same pool. All 16 learned selections must
            # have identical DNA and values in the corresponding exhaustive pass.
            path=f"p{p}_s{i}.jsonl"
            def first(folder,method,n):
                with (folder/f"h{h}/queries/{method}_r{j}"/path).open() as stream:
                    next(stream)
                    items=[json.loads(next(stream)) for _ in range(n)]
                return {tuple(x["dna"]):x["objective"] for x in items}
            n=ex[0]["evaluated"]
            exhaustive=first(ROOT/"results","exact_score",n)
            selected=first(OLD.parent,"quota",min(n,16))
            assert selected.items()<=exhaustive.items() and len(selected)==16
            gap=np.log(max(exhaustive.values())/max(selected.values()))
            pool_stats.append(dict(h=h,polytope_index=p,start_index=i,replicate=j,
                                   first_feasible=n,first_retained=len(selected),first_log_gap=gap,
                                   pools=len(ex),pools_at_100=sum(e["before"]<100 for e in ex),
                                   proposals=sum(e["proposals"] for e in ex),feasible=sum(e["feasible"] for e in ex),
                                   queries=sum(e["evaluated"] for e in ex),retained=sum(len(e["retained_queries"]) for e in ex),
                                   wall_sec=r["wall_sec"]))
    assert len(by_key)==240 and len(pool_stats)==120
    write("pools.csv",sorted(pool_stats,key=lambda r:(key(r),r["replicate"])))
    audited=defaultdict(list)
    for folder,method in [(OUT,"exact_score"),(OLD,"quota")]:
        for r in read(folder/"solution_audit.csv"):
            if r["arm"].startswith(method+"_r"):
                k=(*key(r),method,int(r["arm"][-1]))
                audited[k].append(r)
    assert set(audited)==set(by_key)
    rows=[]
    for k,(seed,vals) in sorted(by_key.items()):
        h,p,i,a,j=k
        cases=sorted(audited[k],key=lambda r:int(r["rank"]))
        assert [int(r["rank"]) for r in cases[:5]]==[1,2,3,4,5]
        assert all(r["retry"]=="True" for r in cases[5:])
        assert float(cases[0]["original_log_volume"])==vals["u_1000"]
        top=max(cases,key=lambda r:float(r["exact_log_volume"]))
        vals.update(recomputed=float(cases[0]["exact_log_volume"]),reranked=float(top["exact_log_volume"]))
        rows.append(dict(h=h,polytope_index=p,start_index=i,method=a,replicate=j,rollout_seed=seed,
                         **vals,checked=len(cases),retries=sum(r["retry"]=="True" for r in cases),
                         recorded_query=cases[0]["query"],best_checked_query=top["query"],best_checked_rank=top["rank"]))
    write("volume_repeats.csv",rows)
    estimates=[]
    for scale in (35,50,"pooled"):
        points=sorted({k[:2] for k in by_key if scale=="pooled" or k[0]==scale})
        for rep in (0,1,"both"):
            js=(0,1) if rep=="both" else (rep,)
            for metric in ("u_50","u_100","u_250","u_500","u_1000","recomputed","reranked"):
                def scores(a):
                    return np.array([np.mean([by_key[h,p,i,a,j][1][metric] for i in (0,1) for j in js]) for h,p in points])
                x,y=scores("quota"),scores("exact_score")
                estimates.append(dict(h=scale,replicate=rep,metric=metric,quota=x.mean(),exact_score=y.mean(),
                                      **paired_stats(x-y)))
                if rep=="both" and scale=="pooled":
                    print(metric,estimates[-1])
    write("volume_effects.csv",estimates)


if __name__=="__main__":
    report()
