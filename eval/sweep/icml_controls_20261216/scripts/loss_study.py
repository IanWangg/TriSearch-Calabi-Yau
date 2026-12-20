"""Evaluate four losses on exactly the same offline volume groups at h=50."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

STUDY = Path(__file__).resolve().parents[1]
VOLUME = STUDY.parent / "zero_shot_prior_20261124"
OLD = VOLUME / "results" / "review_ablations"
sys.path.insert(0, str(VOLUME / "scripts"))
from eval_standard_ml_metrics import _cluster_boot, compute_poly_standard_metrics, score_ckpts
import plot_design_diagnostics as plots

LOSS_NAMES = {"raw_mse": "MSE", "std_mse": "Group MSE", "pair_unif": "Gap only", "pair_top": "Top-weighted"}


def checkpoint(loss, seed):
    if loss == "pair_top":
        stem = f"r2_v2_s{seed}"
        parent = VOLUME / "checkpoints" / "phase4"
        history = VOLUME / "results" / "phase4"
    else:
        stem = f"r2_v2_{loss}_s{seed}"
        new = seed != 0 and loss != "raw_mse"
        parent = STUDY / "checkpoints" if new else VOLUME / "checkpoints" / "review_ablations"
        history = STUDY / "results" / "training" if new else OLD
    path = parent / f"{stem}.pt"
    metadata = json.loads((history / f"{stem}.json").read_text())
    expected = "v2_circuits_pd" + ("" if loss == "pair_top" else f"_{loss}")
    assert metadata["seed"] == seed and metadata["variant"] == expected
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == metadata["ckpt_sha256"], path
    return path, dict(seed=seed, sha256=digest, epochs=len(metadata["history"]), best_epoch=metadata["best_epoch"])


def measure(device, verify_only, *, hit_file=None):
    original = json.loads((OLD / "standard_ml_metrics.json").read_text())["h50_zeroshot"]
    polys = list(range(10))
    print("Loading the ten offline polytopes.", flush=True)
    cache = {p: torch.load(VOLUME / "cache" / "h11_50_states" / f"poly{p}.pt",
                           map_location="cpu", weights_only=False) for p in polys}
    assert sum(len(cache[p]["groups"]) for p in polys) == 3277
    scores, hits, checkpoints = {}, {}, {}
    for loss in LOSS_NAMES:
        seeds = [0] if verify_only and loss in ("std_mse", "pair_unif") else [0, 1, 2]
        paths, checkpoints[loss] = zip(*(checkpoint(loss, seed) for seed in seeds))
        members = {}
        mean, _ = score_ckpts(list(paths), cache, None, polys, device, member_scores=members)
        for seed in seeds:
            name = f"{loss}_s{seed}"
            scores[name] = compute_poly_standard_metrics(
                {p: members[p][seed] for p in polys}, cache, polys, seed=50
            )
        if len(seeds) == 3:
            hits[loss] = {}
            scores[loss] = compute_poly_standard_metrics(mean, cache, polys, seed=50, hits_by_group=hits[loss])
        for name in (f"{loss}_s0", loss):
            if name not in scores:
                continue
            d = scores[name]
            assert d["spearman"]["n"] == 10 and d["ndcg_pool"]["n"] == 1769 and d["hit25_opt"]["n"] == 1396
            print(name, *(f'{d[k]["mean"]:.6f}' for k in ("spearman", "ndcg_pool", "hit25_opt")), flush=True)
            old_key = {"raw_mse": "v2_raw_mse_ens3", "pair_top": "v2_r2_ens3"}.get(name, f"v2_{name}")
            if old_key in original:
                for metric in ("spearman", "ndcg_pool", "hit25_opt"):
                    # Permit only negligible changes from GPU arithmetic in the archived comparisons.
                    assert abs(d[metric]["mean"] - original[old_key][metric]["mean"]) < 0.0005, (name, metric)
        del members, mean
    top = hits["pair_top"]
    pairs = {}
    for loss, method in hits.items():
        if loss == "pair_top":
            continue
        assert method.keys() == top.keys()
        paired = _cluster_boot([top[k] - method[k] for k in top], [p for p, i in top], n_boot=2000, seed=50)
        assert abs(paired["mean"] - (scores["pair_top"]["hit25_opt"]["mean"] -
                                    scores[loss]["hit25_opt"]["mean"])) < 1e-12
        pairs[loss] = paired
        print("Top-weighted minus", loss, paired, flush=True)
    if hit_file is not None:
        with hit_file.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["polytope_index", "group_index", *hits])
            for key in sorted(top):
                writer.writerow([*key, *(int(method[key]) for method in hits.values())])
    return dict(checkpoints=checkpoints, metrics=scores, hit_differences=pairs)


def draw(report):
    metrics = json.loads((OLD / "standard_ml_metrics.json").read_text())
    metrics["h50_zeroshot"].update(report["metrics"])
    diagnostics = json.loads((OLD / "design_diagnostics.json").read_text())
    plots.IMAGES = STUDY / "plots"
    plots.IMAGES.mkdir(parents=True, exist_ok=True)
    labels = [("Random", "random")] + [(v, k) for k, v in LOSS_NAMES.items()]
    plots.draw_ranking(metrics, diagnostics["pair_weights"], models=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--verify-only", action="store_true", help="Check archived checkpoints without writing.")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    out = STUDY / "results" / "analysis" / "offline_losses.json"
    if args.plot_only:
        draw(json.loads(out.read_text()))
        return
    if not args.verify_only:
        out.parent.mkdir(exist_ok=True, parents=True)
    report = measure(torch.device(args.device), args.verify_only,
                     hit_file=None if args.verify_only else out.with_name("offline_hits.csv"))
    if not args.verify_only:
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        draw(report)


if __name__ == "__main__":
    main()
