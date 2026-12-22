"""Rebuild every Exact Score checkpoint, queue and audit subset without a model."""
import argparse
from collections import Counter
from hashlib import sha256
import heapq
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent / "icml_revision_20261220"
sys.path.insert(0, str(PREV / "scripts"))
from solutions import get_retries


def check_search(run, rows):
    assert run["objective_queries"] == 1000 and run["budget_overshoot"] == 0
    assert run["termination_reason"] == "budget_exhausted"
    assert len(rows) == 1001 and len({tuple(r["dna"]) for r in rows}) == 1001
    incumbent = -math.inf
    curve = run["curve"]
    for i, row in enumerate(rows):
        assert row["query"] == i and row["version"] == 1
        assert 0 < row["objective"] < math.inf
        incumbent = max(incumbent, row["objective"])
        if str(i) in curve:
            assert math.log(incumbent) == curve[str(i)]
    assert set(curve) == {"0","50","100","250","500","1000"}
    assert run["best_lnV"] == curve["1000"]
    queue = [(-rows[0]["objective"], 0, rows[0]["dna"])]
    before = seq = 0
    for ev in run["expansions"]:
        parent = ev["parent_dna"]
        assert heapq.heappop(queue)[2] == parent
        n = ev["evaluated"]
        assert ev["before"] == before and 0 <= ev["feasible"] <= ev["proposals"] <= 128
        assert n == min(1000-before, ev["feasible"])
        retained = ev["retained_queries"]
        assert len(set(retained)) == len(retained) == min(n, 16)
        siblings = range(before+1, before+n+1)
        assert set(retained).issubset(siblings)
        rank = {q:i for i,q in enumerate(retained)}
        ordered = sorted(siblings, key=lambda q:(-rows[q]["objective"], rank.get(q, n)))
        count = Counter()
        tier = {}
        for q in ordered:
            face, = [j for j,(a,b) in enumerate(zip(parent,rows[q]["dna"],strict=True)) if a!=b]
            tier[q] = count[face]
            count[face] += 1
        if n > 16:
            ordered.sort(key=tier.get)
        assert ordered[:16] == retained
        for q in retained:
            seq += 1
            heapq.heappush(queue,(-rows[q]["objective"],seq,rows[q]["dna"]))
        before += n
    assert before == 1000


def check(prepare=False, partial=False):
    cases, hashes = [], []
    total = 0
    for h, pairs in [(35,80),(50,40)]:
        src = ROOT / f"results/h{h}"
        ref = PREV / f"results/h{h}"
        key = lambda r: (r["polytope_index"], r["start_index"], int(r["algorithm"][-1]))
        controls = {key(r):r for r in map(json.loads,(ref/"rollouts.jsonl").open())
                    if r["algorithm"].startswith("quota_r")}
        runs = sorted(map(json.loads,(src/"rollouts.jsonl").open()), key=key)
        assert len({key(r) for r in runs}) == len(runs)
        if not partial:
            assert len(runs) == len(controls) == pairs
        retries = get_retries(ROOT/f"logs/h{h}.log", src)
        found = set()
        for run in runs:
            p,i,seed = key(run)
            alg = run["algorithm"]
            assert alg == f"exact_score_r{seed}"
            assert all(run[k]==controls[key(run)][k] for k in ("seed","codebook_sha256","init_lnV"))
            name = f"p{p}_s{i}.jsonl"
            path = src/"queries"/alg/name
            hashes.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n")
            rows = list(map(json.loads,path.open()))
            with (ref/"queries"/f"quota_r{seed}"/name).open() as r:
                assert rows[0] == json.loads(next(r))
            check_search(run, rows)
            for j, row in enumerate(sorted(rows,key=lambda r:-r["objective"]),1):
                retry = row["state_sha256"] in retries
                if retry:
                    found.add(row["state_sha256"])
                if j <= 5 or retry:
                    cases.append(dict(h=h,polytope_index=p,start_index=i,arm=alg,
                                      winning=j==1,retry=retry,rank=j,**row))
        print(f"h={h} verified {len(runs)} trajectories and {len(found)} distinct rescaled states")
        total += len(runs)
        if not partial:
            assert found == retries
            if prepare:
                manifest = dict(rollouts_sha256=sha256((src/"rollouts.jsonl").read_bytes()).hexdigest(),
                                state_sha256=sorted(retries))
                (src/"rescaled_states.json").write_text(json.dumps(manifest,indent=2)+"\n")
    output = ROOT/"results"
    if prepare:
        folder = output / "certificates"
        folder.mkdir(exist_ok=True)
        (folder/"cases.jsonl").write_text("".join(json.dumps(r)+"\n" for r in cases))
        if not partial:
            (output/"trajectories.sha256").write_text("".join(hashes))
    else:
        import csv
        assert not partial and (output/"trajectories.sha256").read_text()=="".join(hashes)
        audit = list(csv.DictReader((output/"supplement/solution_audit.csv").open()))
        for a,r in zip(audit,cases,strict=True):
            for k in ("h","polytope_index","start_index","arm","query","state_sha256","rank","winning","retry"):
                assert a[k] == str(r[k])
    print(f"{total} searches, {len(cases)} audit records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    check(args.prepare,args.partial)
