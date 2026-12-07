"""Validate the old query prefix and compare the paired runs through query 1,000."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from run_budget_1000 import CHECKPOINT_SHA, INPUT, OUT
from run_study import CONFIGS, METHODS, RESULTS, SEED, STUDY
from eval.config import derive_seed
from eval.results.plotting import combine_comparisons
from eval.setup import load_eval_setup


def query_prefix(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            q = row["query_index"]
            if q <= 100:
                key = (row["algorithm"], row["polytope_index"], row["start_index"], q)
                rows[key] = (row["seed"], hashlib.sha256(row["state_key"].encode()).digest(),
                             row.get("dna"), row["objective"], row["best_objective"])
    return rows


def collect():
    pairs, curves, audits = [], {}, []
    for h in (25, 30):
        original = RESULTS / f"h11_{h}"
        old = query_prefix(original / "queries.jsonl")
        old_rollouts = {(r["algorithm"], r["polytope_index"], r["start_index"]): r
                        for r in map(json.loads, (original / "rollouts.jsonl").read_text().splitlines())}
        original_setup = load_eval_setup(CONFIGS / f"h11_{h}_setup")
        original_spec = json.loads((original / "config.json").read_text())["spec"]
        curves[h] = []
        for row in original_setup.rows:
            poly = row["polytope_index"]
            shard = load_eval_setup(INPUT / f"poly_{poly}")
            if shard.rows != [row] or shard.metadata["original_setup_id"] != original_setup.setup_id:
                raise ValueError(f"Saved starts differ for polytope {poly}")
            dirs = [OUT / f"poly_{poly}" / method for method in METHODS]
            comparison = combine_comparisons(dirs)
            if comparison.setup_id != shard.setup_id:
                raise ValueError(f"Result setup differs for {poly}")
            codebook = Path("cyopt_encoding") / f"polytope_{poly}.json"
            digest = json.loads((original / codebook).read_text())["codebook_sha256"]
            for method, directory in zip(METHODS, dirs):
                config = json.loads((directory / "config.json").read_text())
                expected = {**original_spec, "num_polytopes": 1, "objective_budget": 1000,
                            "memory_budget_gb": 4, "algorithms": [method]}
                if config["spec"] != expected or json.loads((directory / codebook).read_text())["codebook_sha256"] != digest:
                    raise ValueError(f"Search config or FRT codebook differs for {method} on {poly}")
                if method == METHODS[1] and (config["face_policy"]["checkpoint_sha256"] != CHECKPOINT_SHA
                                            or not config["face_policy"]["device"].startswith("cuda")):
                    raise ValueError("Incorrect policy checkpoint or device")
                prefix = query_prefix(directory / "queries.jsonl")
                for s in range(2):
                    key = method, poly, s
                    r, previous = comparison.rollouts[key], old_rollouts[key]
                    if (r["seed"] != previous["seed"] or r["initial_state_key"] != previous["initial_state_key"]
                        or not math.isclose(r["initial_objective"], previous["initial_objective"], rel_tol=1e-9)):
                        raise ValueError(f"Seed or initial FRST differs at {key}")
                    if not 100 <= r["objective_queries"] <= 1000 or r["budget_overshoot"] != 0:
                        raise ValueError(f"Unexpected query usage at {key}")
                    equal = []
                    for q in range(101):
                        a, b = old[*key,q], prefix[*key,q]
                        equal.append(a[:3] == b[:3] and all(math.isclose(x,y,rel_tol=1e-8)
                                                            for x,y in zip(a[3:],b[3:])))
                    audits.append(dict(method=method, polytope=poly, start=s, matching=sum(equal),
                                       first_mismatch=next((q for q, ok in enumerate(equal) if not ok), None)))
            differences = []
            for s in range(2):
                keys = [(name,poly,s) for name in METHODS]
                base, policy = (comparison.curves[k] for k in keys)
                rb, rp = (comparison.rollouts[k] for k in keys)
                delta = np.log(policy) - np.log(base)
                differences.append(delta)
                pairs.append(dict(h11=h, polytope=poly, start=s, source_id=row["source_id"],
                                  baseline_queries=rb["objective_queries"], policy_queries=rp["objective_queries"],
                                  baseline_expansions=rb["expansion_count"], policy_expansions=rp["expansion_count"],
                                  baseline_100=base[100], policy_100=policy[100], baseline_1000=base[-1],
                                  policy_1000=policy[-1], delta_log_1000=delta[-1],
                                  change_in_delta_log=delta[-1]-delta[100]))
            curves[h].append(differences)
    return pairs, curves, audits


def statistics(curves):
    # The same polytope resample is used at all depths and retains both starts.
    rng = np.random.default_rng(derive_seed(SEED, "cluster_bootstrap"))
    samples, weights = {}, {}
    for h in (25,30):
        samples[h] = np.asarray(curves[h])
        if samples[h].shape != (12, 2, 1001):
            raise ValueError(f"Incomplete curve set for h11={h}")
        indices = rng.choice(12, size=(10000,12))
        weights[h] = np.stack([(indices == i).sum(axis=1) for i in range(12)], axis=1) / 12
    report, bands = {}, {}
    for label, groups in (("25",(25,)), ("30",(30,)), ("overall",(25,30))):
        observed = np.concatenate([samples[h] for h in groups]).reshape(-1,1001)
        means = observed.mean(axis=0)
        boot = sum(weights[h] @ samples[h].mean(axis=1) for h in groups)/len(groups)
        bounds = np.quantile(boot, [.025,.975], axis=0)
        bands[label] = np.exp(np.vstack((means, bounds)))
        metrics = {}
        for q in (100,250,500,1000):
            vals = observed[:,q]
            metrics[str(q)] = dict(ratio=float(np.exp(means[q])), ci95_ratio=np.exp(bounds[:,q]).tolist(),
                                   wins=int((vals>1e-8).sum()), ties=int((abs(vals)<=1e-8).sum()),
                                   losses=int((vals < -1e-8).sum()), median_ratio=float(np.exp(np.median(vals))))
        metrics["change_100_to_1000"] = dict(ratio_of_ratios=float(np.exp(means[-1]-means[100])),
            ci95_ratio=np.exp(np.quantile(boot[:,-1]-boot[:,100], [.025,.975])).tolist())
        report[label] = metrics
    return report, bands


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs, curves, audits = collect()
    report, bands = statistics(curves)
    report["protocol"] = dict(checkpoint_sha256=CHECKPOINT_SHA, polytopes=24, paired_starts=len(pairs),
                              budget_per_start=1000, resampling_unit="polytope_within_h11",
                              bootstrap_samples=10000, rollout_count=len(audits),
                              baseline_queries=sum(r["baseline_queries"] for r in pairs),
                              policy_queries=sum(r["policy_queries"] for r in pairs),
                              fully_matching_100_query_prefixes=sum(a["first_mismatch"] is None for a in audits))
    write_csv(OUT / "paired.csv", pairs)
    write_csv(OUT / "prefix_audit.csv", audits)
    (OUT / "paired_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot = STUDY / "plots" / "budget_1000"
    plot.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1,3,figsize=(11,3.4),sharex=True,sharey=True,constrained_layout=True)
    for ax, (group, values), color in zip(axes,bands.items(),("#176377","#ac502f","#384b80")):
        mean, low, high = values
        ax.axhline(1,color="0.35",lw=1)
        ax.axvline(100,color="0.65",lw=0.8,ls=":")
        ax.fill_between(np.arange(1001),low,high,color=color,alpha=.17,linewidth=0)
        ax.plot(mean,color=color,lw=1.5)
        ax.set(xlim=(0,1000),xlabel="Objective queries per start",
               title="All 48 paired starts" if group=="overall" else rf"$h^{{1,1}}={group}$")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Best volume ratio (learned / uniform)")
    fig.savefig(plot / "paired_volume_ratio.png",dpi=180)
    plt.close(fig)
    print(json.dumps(report["overall"]), flush=True)


if __name__ == "__main__":
    main()
