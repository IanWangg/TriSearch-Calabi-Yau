"""Audit the released tables from a self-contained manuscript supplement, using only NumPy."""
from pathlib import Path
import argparse
import csv
import json
import hashlib

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(folder):
    samples = {(r["h11"],r["polytope_index"]):r for r in map(json.loads,(folder/"starts.jsonl").read_text().splitlines())}
    identities = {r["source_id"] for r in samples.values()}
    assert len(samples)==len(identities)==60
    manifest = read(folder/"instances.csv")
    starts = {(int(r["h"]),int(r["polytope_index"]),int(r["start_index"])):r for r in manifest}
    assert len(starts)==len(manifest)==120
    for (h,p,s),item in starts.items():
        r = samples[h,p]
        assert item["source_id"]==r["source_id"]
        points = r["vertices"]
        simplices = r["frst_list"][s]["simplices"]
        assert len(simplices) and all(len(set(t))==5 and 0 in t and min(t)>=0 and max(t)<len(points) for t in simplices)
        assert len({m["two_face_hash"] for m in r["start_metadata"]})==2
        assert item["two_face_hash"]==r["start_metadata"][s]["two_face_hash"]
        assert int(item["sampler_seed"])==r["start_metadata"][s]["seed"]
        assert int(item["shared_figures_5_to_7"])==int(h!=25 and "mori" in item["tasks"].split())
    print("60 test polytopes and 120 starts. All simplex indices refer to supplied lattice points.")
    fits = read(folder/"fit_splits.csv")
    assert len(fits)==3*(300+59)
    for t in ("volume","axion","mori"):
        a,b = [{x["source_id"] for x in fits if x["task"]==t and x["split"]==split} for split in ("train","dev")]
        assert len(a)==300 and len(b)==59 and not (a & b or a & identities or b & identities)
    reprs = read(folder/"representatives.csv")
    assert sorted((int(x["h"]),int(x["polytope_index"]),int(x["start_index"])) for x in reprs)==sorted(starts)
    assert all(x["identical_basis_generators_charges"]=="True" for x in reprs)
    for group in [[x for x in reprs if x["h"]!="25"],[x for x in reprs if x["h"]=="25"]]:
        print(len(group), "pairs,",sum(r["different_full_frst"]=="True" for r in group),"distinct full FRST pairs")
        print("max intersection change",max(float(x["max_kappa_diff"]) for x in group))
        for metric in ("log_volume","log_axion","rays"):
            print("max",metric,"change",max(abs(float(x["input_"+metric])-float(x["decoded_"+metric])) for x in group))
    raw = read(folder/"per_start.csv")
    obs = {(r["task"],int(r["h"]),int(r["polytope_index"]),int(r["start_index"]),r["method"]): r for r in raw}
    assert len(obs)==len(raw)==1620
    for (task,h,p,s,m),r in obs.items():
        assert task in starts[h,p,s]["tasks"].split()
        assert int(r["budget"])==(500 if task=="mori" and h!=25 else 1000)
        trajectory = [float(r[f"u_{q}"]) for q in (0,50,100,250,500,1000) if q<=int(r["budget"])]
        assert np.isfinite(trajectory).all() and min(np.diff(trajectory))>=0
        assert abs(trajectory[0]-float(obs[task,h,p,s,"dpp"]["u_0"]))<1e-8
        if m in ("permuted_scores","aligned_scores"):
            assert r["seed"]==obs[task,h,p,s,"dpp"]["seed"]
            if m=="aligned_scores":
                assert trajectory==[float(obs[task,h,p,s,"dpp"][f"u_{q}"]) for q in (0,50,100,250,500,1000)]
            if m=="permuted_scores":
                payload=json.dumps([int(r["seed"]),"score_permutation"],separators=(",",":")).encode()
                assert int(r["score_shuffle_seed"])==int.from_bytes(hashlib.sha256(payload).digest()[:4],"little")
    by_poly = read(folder/"per_instance.csv")
    assert len(by_poly)==780
    expected = {(task,h,p,q) for (h,p,s),item in starts.items() for task in item["tasks"].split()
                for q in (0,50,100,250,500,1000) if q<=int(obs[task,h,p,s,"dpp"]["budget"])}
    assert len(expected)==780
    for r in by_poly:
        task,h,p,q=r["task"],int(r["h"]),int(r["polytope_index"]),int(r["queries"])
        expected.remove((task,h,p,q))
        for m in ("dpp","uniform","cached","random_pool","top_16","aligned_scores","permuted_scores"):
            if not r[m]:
                assert (h==25 and m in ("random_pool","top_16")) or (m in ("aligned_scores","permuted_scores")
                        and (task!="volume" or h not in (35,50)))
                continue
            v = sum(float(obs[task,h,p,s,m][f"u_{q}"]) for s in (0,1))/2
            assert abs(float(r[m])-v)<1e-11
            if "gain_over_"+m in r:
                assert abs(float(r["gain_over_"+m])-(float(r["dpp"])-v))<1e-11
        if r["aligned_scores"]:
            assert abs(float(r["aligned_minus_permuted"])-(float(r["aligned_scores"])-float(r["permuted_scores"])))<1e-11
    assert not expected
    rows = read(folder/"permutation.csv")
    assert len(rows)==36
    for stat in rows:
        targets=[r for r in by_poly if r["task"]=="volume" and r["h"] in ("35","50")
                 and r["queries"]==stat["queries"] and stat["scale"] in (r["h"],"pooled")]
        targets.sort(key=lambda r:(int(r["h"]),int(r["polytope_index"])))
        v,w = (np.array([float(r[stat[k]]) for r in targets]) for k in ("left","right"))
        d=v-w
        n=len(d)
        assert n==int(stat["n"])
        idx=np.random.default_rng(194).integers(0,n,size=(20_000,n))
        lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
        np.testing.assert_allclose([v.mean(),w.mean(),d.mean(),lo,hi],
            [float(stat[k]) for k in ("left_mean","right_mean","mean","lower","upper")],atol=1e-11,rtol=0)
        assert [int(stat[k]) for k in ("wins","ties","losses")]==[sum(d>0),sum(d==0),sum(d<0)]
        if (stat["scale"],stat["queries"],stat["left"],stat["right"])==("pooled","1000","aligned_scores","permuted_scores"):
            loo=(d.sum()-d)/(n-1)
            print("Full-budget mean gain after omitting each polytope:",loo.min(),loo.max())
    print("All start-level and per-instance comparisons and 36 permutation summaries checked.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement",type=Path)
    check(parser.parse_args().supplement)
