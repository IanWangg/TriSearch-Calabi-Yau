"""Existing volume diagnostics, each using its original rollout key. No new evaluations."""
import json
import numpy as np
from collect_results import ROOT, VOLUME, CHECKPOINTS, paired_stats, write
from eval.config import derive_seed


def main():
    aliases = {"r2_face_strat_c1": "quota", "uniform_face_strat_c1": "random_quota",
               "r2_top_m": "top"}
    observations, results = [], []
    for h,n,split in [(30,15,"test"),(35,20,"ood")]:
        runs={}
        for r in map(json.loads, (VOLUME/f"concern1_{split}_h{h}/rollouts.jsonl").open()):
            alg=r["algorithm"]
            if alg not in aliases:
                continue
            p,i=r["polytope_index"],r["start_index"]
            assert r["seed"]==derive_seed(0,"rollout",alg,p,i)
            assert r["objective_queries"]==1000 and r["budget_overshoot"]==0
            assert r["termination_reason"]=="budget_exhausted"
            assert r["curve"]["1000"]==r["best_lnV"]
            row=dict(h=h,polytope_index=p,start_index=i,method=aliases[alg],seed=r["seed"],
                     faces=r["mean_unique_faces_per_gen"],
                     **{f"u_{q}":r["curve"][str(q)] for q in CHECKPOINTS})
            assert (p,i,aliases[alg]) not in runs
            runs[p,i,aliases[alg]]=row
        points=sorted({p for p,i,m in runs})
        assert len(points)==n and len(runs)==6*n
        for p in points:
            for i in (0,1):
                assert len({runs[p,i,m]["u_0"] for m in aliases.values()})==1
        observations.extend(runs[k] for k in sorted(runs))
        for metric in ("faces","u_50","u_100","u_250","u_500","u_1000"):
            means={m:np.array([np.mean([runs[p,i,m][metric] for i in (0,1)]) for p in points])
                   for m in aliases.values()}
            for other in ("random_quota","top"):
                a,b=means["quota"],means[other]
                r=dict(h=h,metric=metric,control=other,quota=a.mean(),reference=b.mean(),**paired_stats(a-b))
                results.append(r)
                if metric in ("u_100","u_1000","faces"):
                    print(h,metric,other,"%.3f %.3f  %+.3f [%+.3f, %+.3f]"%
                          (a.mean(),b.mean(),r["mean"],r["lower"],r["upper"]))
    out=ROOT/"results/supplement"
    out.mkdir(exist_ok=True,parents=True)
    write(out/"selection_runs.csv",observations)
    write(out/"selection_effects.csv",results)


if __name__=="__main__":
    main()
