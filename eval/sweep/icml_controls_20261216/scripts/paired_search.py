"""Validate matched starts and reproduce paired comparisons in main_new.tex."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.config import derive_seed

STUDY = Path(__file__).resolve().parents[1]
VOLUME = STUDY.parent / "zero_shot_prior_20261124" / "results"
MULTI = STUDY.parent / "multi_objective_prior_20261129" / "results"
OBJECTIVES = {"volume": "max_kcup", "axion": "max_lightest_axion_f", "mori": "min_mori_cap"}
METHODS = {"dpp": "r2_dpp_map", "uniform": "face_mutation_befs", "cached": "cyopt_ga_cached",
           "top_16": "r2_top_m", "random_pool": "face_mutation_befs_randomK", "mse_dpp": "v2_raw_mse_dpp",
           "gap_dpp": "v2_pair_unif_dpp", "std_mse_dpp": "v2_std_mse_dpp"}
SOURCE = {30: "concern1_test_h30", 35: "concern1_ood_h35", 50: "phase5_h50_p10s2"}
LOSS_CONTROLS = ("gap_dpp", "std_mse_dpp")
EXPERIMENTS = [("volume", 50, "top_16"), ("volume", 50, "random_pool"),
               ("volume", 35, "mse_dpp"), ("volume", 50, "mse_dpp")] + [
                   (task, h, "random_pool") for task in ("axion", "mori") for h in SOURCE]
EXPERIMENTS += [("volume", h, method) for h in (35, 50) for method in LOSS_CONTROLS]


def paired_stats(delta):
    """One difference per polytope. The two starts always stay together."""
    x = np.asarray(delta, dtype=float)
    assert x.ndim == 1 and np.isfinite(x).all() and x.size
    draws = np.random.default_rng(194).choice(x, size=(20_000, len(x))).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(n=len(x), mean=x.mean(), lower=lo, upper=hi,
                wins=int((x > 0).sum()), ties=int((x == 0).sum()), losses=int((x < 0).sum()))


def rollout_path(task, h, method):
    if (task, h, method) in EXPERIMENTS:
        folder = STUDY / "results" / f"{task}_h{h}_{method}"
    elif method == "mse_dpp":
        folder = VOLUME / "review_ablations" / "mse_test_h30"
    elif task == "volume":
        folder = VOLUME / SOURCE[h]
    else:
        split = "test" if task == "axion" and h == 30 else "ood"
        folder = MULTI / OBJECTIVES[task] / f"eval_{split}_h{h}"
    return folder / "rollouts.jsonl"


def read_curve(row, task, budget):
    p, s = row["polytope_index"], row["start_index"]
    assert row["seed"] == derive_seed(0, "rollout", row["algorithm"], p, s)
    assert row["objective_queries"] == budget and row["budget_overshoot"] == 0
    assert row["termination_reason"] == "budget_exhausted"
    assert 0 <= row["score_sec"] <= row["wall_sec"] and row["wall_sec"] > 0
    if task == "volume":
        curve = row["curve"]
        assert curve["0"] == row["init_lnV"] and curve[str(budget)] == row["best_lnV"]
    else:
        assert row["objective"] == OBJECTIVES[task]
        curve = row["curve_utility"]
        assert curve["0"] == row["init_utility"] and curve[str(budget)] == row["best_utility"]
        for q, value in row["curve_raw"].items():
            if task == "mori":
                assert float(value).is_integer() and value >= 0 and -value == curve[q]
            else:
                assert value == curve[q]
    qs = [0, 50, 100, 250, 500] + ([1000] if budget == 1000 else [])
    assert sorted(map(int, curve)) == qs
    values = [curve[str(q)] for q in qs]
    assert np.isfinite(values).all() and np.all(np.diff(values) >= 0)
    return dict(zip(qs, values))


def collect(check_only=False, observations=None):
    grouped, summaries, sources = {}, [], []
    face_counts = {}
    total = queries = 0
    for task in OBJECTIVES:
        budget = 500 if task == "mori" else 1000
        for h in SOURCE:
            n = 10 if task == "mori" else {30: 15, 35: 20, 50: 10}[h]
            first = {30: 4090, 35: 0, 50: 225}[h]
            keys = [(p, s) for p in range(first, first + n) for s in (0, 1)]
            methods = grouped[task, h] = {}
            for method, algo in METHODS.items():
                if task != "volume" and method == "mse_dpp":
                    continue
                if method in LOSS_CONTROLS and (task != "volume" or h == 30):
                    continue
                source = rollout_path(task, h, method)
                new = (task, h, method) in EXPERIMENTS
                lines = source.read_text().splitlines() if source.exists() else []
                rows = {}
                for row in map(json.loads, lines):
                    if row["algorithm"] != algo:
                        assert not new
                        continue
                    key = row["polytope_index"], row["start_index"]
                    assert key in keys and key not in rows, (source, key)
                    rows[key] = row
                curves = {key: read_curve(row, task, budget) for key, row in rows.items()}
                if method != "dpp":
                    for key, curve in curves.items():
                        initial = methods["dpp"][0].ravel()[keys.index(key)]
                        assert np.isclose(curve[0], initial, atol=1e-8, rtol=0), (source, key, initial, curve[0])
                if new:
                    total += len(rows)
                    queries += budget * len(rows)
                    print(f"{task:6} h={h} {method:12} {len(rows):2}/{len(keys)} starts")
                    if check_only and len(rows) < len(keys):
                        continue
                assert sorted(rows) == keys, (source, algo, len(rows), len(keys))
                if observations is not None:
                    for p, s in keys:
                        row = rows[p, s]
                        observations.append(dict(
                            task=task, h=h, polytope_index=p, start_index=s, method=method,
                            seed=row["seed"], new=int(new), budget=budget,
                            **{f"u_{q}": curves[p, s].get(q) for q in (0, 50, 100, 250, 500, 1000)},
                            wall_sec=row["wall_sec"], score_sec=row["score_sec"],
                            faces=row.get("mean_unique_faces_per_gen"),
                        ))
                methods[method] = {
                    q: np.array([curves[key][q] for key in keys]).reshape(n, 2) for q in curves[keys[0]]
                }
                if new and not check_only:
                    summary = json.loads(source.with_name("summary.json").read_text())
                    assert (summary["n_starts"], summary["n_polytopes"], summary["budget"]) == (len(keys), n, budget)
                    assert set(summary["methods"]) == {algo}
                    field = "best_lnV" if task == "volume" else "best_utility"
                    reported = summary["methods"][algo][field]["mean"]
                    assert np.isclose(reported, methods[method][budget].mean(), atol=1e-12, rtol=0)
                sources.append(dict(task=task, h=h, method=method, algorithm=algo,
                                    path=str(source.relative_to(STUDY.parents[2])),
                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest(), starts=len(rows)))
                coverage = [rows[k]["mean_unique_faces_per_gen"] for k in keys
                            if rows[k].get("mean_unique_faces_per_gen") is not None]
                if method in ("dpp", "top_16"):
                    assert len(coverage) == len(keys) and all(1 <= value <= 16 for value in coverage)
                    face_counts[task, h, method] = np.asarray(coverage).reshape(n, 2)
                sign = -1 if task == "mori" else 1
                summaries.append(dict(task=task, h=h, method=method, n=n, budget=budget,
                                      raw_100=sign * methods[method][100].mean(),
                                      raw_half=sign * methods[method][budget // 2].mean(),
                                      raw_full=sign * methods[method][budget].mean(),
                                      minutes=np.mean([r["wall_sec"] for r in rows.values()]) / 60,
                                      score_sec=np.mean([r["score_sec"] for r in rows.values()]),
                                      faces=np.mean(coverage) if len(coverage) == len(keys) else None))
    print(f"Checked {total} new starts and {queries} new queries.")
    if not check_only:
        assert (total, queries) == (370, 340_000)
    return grouped, summaries, sources, face_counts


def comparisons(grouped, face_counts):
    results, coverage = [], []
    for task in OBJECTIVES:
        budget = 500 if task == "mori" else 1000
        scales = [("extrapolation", (30, 35, 50) if task == "mori" else (35, 50))]
        scales += [(str(h), (h,)) for h in SOURCE]
        if task == "volume":
            scales.append(("selection", (30, 35)))
        for name, hs in scales:
            by_selector = {method: np.concatenate([face_counts[task, h, method] for h in hs])
                           for method in ("dpp", "top_16")}
            dpp, greedy = by_selector["dpp"], by_selector["top_16"]
            coverage.append(dict(task=task, scale=name, dpp=dpp.mean(), top_16=greedy.mean(),
                                 **paired_stats((dpp - greedy).mean(axis=1))))
            values = {method: {q: np.concatenate([grouped[task, h][method][q] for h in hs]) for q in curves}
                      for method, curves in grouped[task, hs[0]].items()}
            pairs = [("dpp", "uniform"), ("dpp", "random_pool"), ("top_16", "random_pool"),
                     ("dpp", "top_16"), ("random_pool", "uniform"), ("dpp", "cached")]
            if task == "volume":
                pairs.append(("dpp", "mse_dpp"))
                pairs.extend(("dpp", method) for method in LOSS_CONTROLS if method in values)
            for a, b in pairs:
                for q in sorted(set(values[a]) - {0}):
                    other = budget if b == "cached" else q
                    diff = (values[a][q] - values[b][other]).mean(axis=1)
                    results.append(dict(task=task, scale=name, method=a, reference=b, q=q, q_ref=other,
                                        **paired_stats(diff)))
    return results, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate available starts without pooling.")
    check = parser.parse_args().check_only
    observations = []
    grouped, summaries, sources, face_counts = collect(check, None if check else observations)
    if check:
        return
    output = STUDY / "results" / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    effects, coverage = comparisons(grouped, face_counts)
    for filename, rows in (("sources", sources), ("observations", observations), ("benchmarks", summaries),
                           ("paired", effects), ("coverage", coverage)):
        with (output / f"{filename}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
