"""Plot paired best-log-volume differences by logical query count on held-out polytopes."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY.parents[2]))
from eval.config import derive_seed
from eval.results.plotting import read_comparison


def main():
    output = STUDY / "plots"
    output.mkdir(exist_ok=True)
    rng = np.random.default_rng(derive_seed(42, "cluster_bootstrap"))
    fig, ax = plt.subplots(figsize=(7.3, 4.2), constrained_layout=True)
    ax.axhline(0, color="0.35", linewidth=0.9)
    rows = []
    for h, color in ((25, "#176377"), (30, "#ac502f")):
        data = read_comparison(STUDY / "results" / f"h11_{h}")
        setup = STUDY / "configs" / f"h11_{h}_setup" / "samples.jsonl"
        polytopes = [json.loads(line)["polytope_index"] for line in setup.read_text().splitlines()]
        means = []
        for poly in polytopes:
            diffs = [np.log(data.curves["face_policy_befs", poly, s])
                     - np.log(data.curves["face_mutation_befs", poly, s]) for s in range(2)]
            means.append(np.mean(diffs, axis=0))
        means = np.stack(means)
        resamples = rng.choice(len(polytopes), size=(10000, len(polytopes)), replace=True)
        boot = np.stack([np.mean(means[indices], axis=0) for indices in resamples])
        lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
        mean = means.mean(axis=0)
        queries = np.arange(len(mean))
        ax.plot(queries, mean, color=color, label=rf"$h^{{1,1}}={h}$")
        ax.fill_between(queries, lower, upper, color=color, alpha=.14, linewidth=0)
        rows.extend((h, q, m, lo, hi) for q, m, lo, hi in zip(queries, mean, lower, upper))
    ax.set(xlim=(0,100), xlabel="Objective queries per start",
           ylabel="Mean paired difference in best ln(volume)",
           title="Learned face selection minus uniform face selection")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"paired_log_volume_gain.{extension}", dpi=180)
    plt.close(fig)
    with (output / "paired_log_volume_gain.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["h11", "query", "mean_log_gain_difference", "pointwise_ci95_lower", "pointwise_ci95_upper"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
