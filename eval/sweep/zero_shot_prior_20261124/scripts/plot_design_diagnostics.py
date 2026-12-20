"""Draw the three diagnostic figures used by paper/main_new.tex from the CYJump study.

The default uses archived results. In the sage environment, --recompute
refreshes the pair weights and batch statistics from the original trajectories,
offline groups and frozen CPU ensemble. It does not call an objective oracle.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
STUDY = ROOT / "eval/sweep/zero_shot_prior_20261124"
RESULTS = STUDY / "results"
IMAGES = ROOT / "paper/images"

INK = "#192F4C"
TEAL = "#007871"
RUST = "#B74C1F"
SLATE = "#58738E"
GRID = "#DDE4EB"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#9BAABB",
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 2.5,
        "font.family": "DejaVu Sans",
        "font.size": 7.1,
        "axes.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def panels(titles):
    fig, axes = plt.subplots(1, 3, figsize=(6.48, 1.71))
    fig.subplots_adjust(left=0.064, right=0.987, top=0.806, bottom=0.222, wspace=0.37)
    for col, (title, ax) in enumerate(zip(titles, axes)):
        fig.text(
            (col + 0.5) / 3,
            0.951,
            f"({chr(97+col)}) {title}",
            fontsize=8.25,
            color=INK,
            weight="bold",
            ha="center",
            va="top",
        )
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    fig.savefig(IMAGES / f"design_{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def differences(h, a, b, budget):
    """Pair by start and average the starts of each polytope."""
    split = {30: "concern1_test_h30", 35: "concern1_ood_h35"}[h]
    rows = (json.loads(line) for line in (RESULTS / split / "rollouts.jsonl").read_text().splitlines())
    values = defaultdict(dict)
    for r in rows:
        if r["algorithm"] in (a, b):
            values[r["polytope_index"], r["start_index"]][r["algorithm"]] = r["curve"][str(budget)]
    assert set(values) == {(p, s) for p, _ in values for s in (0, 1)}
    return np.array([values[k][a] - values[k][b] for k in sorted(values)]).reshape(-1, 2).mean(axis=1)


def draw_moves(diag, *, jump_gains=None, name="search_moves"):
    fig, (a, b, c) = panels(["Five flips or one jump", "Joint feasibility", "Which move wins?"])
    y = np.array(diag["flip_valley"]["valley_example"]["path_lnV"])
    x = np.arange(len(y))
    a.axhline(y[0], color=SLATE, ls=":", lw=0.8)
    a.plot(x, y, color=SLATE, lw=1.25)
    a.scatter(x, y, c=np.where(y < y[0], RUST, INK), s=15, zorder=3)
    a.set(
        xlim=(-0.25, 5.26),
        ylim=(10.25, 13.22),
        xticks=x,
        yticks=[10.5, 11.5, 12.5],
        xlabel="Flips on one face",
        ylabel="Log volume",
    )
    a.annotate(
        "",
        xy=(x[-1], y[-1]),
        xytext=(0, y[0]),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.35, connectionstyle="arc3,rad=-0.34"),
    )
    a.text(0.18, 12.64, f"+{y[-1]-y[0]:.2f}", color=TEAL, weight="bold", fontsize=8)
    for h, color, marker in [(30, RUST, "o"), (35, SLATE, "s"), (50, TEAL, "^")]:
        rates = diag["multiface_regularity"][f"h{h}"]
        b.plot(
            range(6),
            [100 * rates[k] for k in ("1", "2", "3", "5", "8", "-1")],
            color=color,
            lw=1.15,
            marker=marker,
            ms=3.1,
            label=f"$h={h}$",
        )
    b.set(
        xticks=range(6),
        xticklabels=["1", "2", "3", "5", "8", "Half"],
        ylim=(20, 94),
        yticks=[30, 50, 70, 90],
        xlabel="Faces resampled",
        ylabel="Feasible proposals",
    )
    b.yaxis.set_major_formatter(PercentFormatter(100))
    b.legend(loc="upper right", handlelength=1.4, handletextpad=0.4, borderaxespad=0, labelspacing=0.23)
    if jump_gains is None:
        jump_gains = {h: differences(h, "face_mutation_befs", "best_first", 1000) for h in (30, 35)}
    c.grid(False)
    c.grid(axis="x", color=GRID, lw=0.5)
    c.spines["left"].set_visible(False)
    for i, h in enumerate((30, 35)):
        d = np.asarray(jump_gains[h])
        wins = np.count_nonzero(d > 0)
        losses = np.count_nonzero(d < 0)
        assert wins + losses == len(d), "Display ties separately before plotting."
        for left, n, color, label in [(0, wins, TEAL, "Uniform Jump"), (wins, losses, RUST, "Flip")]:
            c.barh(1-i, n, left=left, height=0.62, color=color, label=label if not i else None)
            if n:
                c.text(left+n/2, 1-i, str(n), ha="center", va="center", color="white", weight="bold")
        print(f"Jump gain at h={h}: {d.mean():.4f}, {wins}/{len(d)} wins")
    c.set(yticks=[1, 0], yticklabels=["$h=30$", "$h=35$"], ylim=(-0.55, 2.04),
          xlim=(0, 20), xticks=range(0, 21, 5), xlabel="Polytopes won at 1,000 queries")
    c.legend(loc="upper center", ncol=2, handlelength=1.1, handletextpad=0.45,
             columnspacing=1.1, borderaxespad=0)
    save(fig, name)


def weight_shares(h):
    """Compare weights within the same groups used to define the shortlist metric."""
    if h == 50:
        import torch

        def offline():
            for i in range(10):
                data = ROOT / "runs/jump_rank_cv_20261104/dataset" / f"poly{i}.pt"
                for g in torch.load(data, map_location="cpu", weights_only=False):
                    yield [c["dlnV"] for c in g["children"] if c["feasible"] and c["dlnV"] is not None]

        groups = offline()
    else:
        training = defaultdict(list)
        for r in (1, 2):
            data = STUDY / "data" / f"trajectories_r{r}" / f"train_h11_{h}.jsonl"
            with data.open() as stream:
                for line in stream:
                    x = json.loads(line)
                    if x["generation_index"] >= 0 and x["feasible"] and x["dlnV"] is not None:
                        key = r, x["polytope_index"], x["start_index"], x["generation_index"]
                        training[key].append(x["dlnV"])
        groups = training.values()
    shares = []
    for values in groups:
        if len(values) < 8 or max(values) <= 1e-6:
            continue
        y = np.asarray(values)
        i, j = np.where(y[:, None] - y[None, :] > 1e-4)
        if not len(i):
            continue
        scale = max(y.std(), 0.5)
        gap = (y[i] - y[j]) / scale
        top = gap * np.exp(1.5 * np.maximum(-6, (y[i] - y.max()) / scale))
        shares.append([w[y[i] < 0].sum() / w.sum() for w in (gap, top)])
    print(f"h={h}: {len(shares)} improving groups")
    gap_pct, top_pct = np.mean(shares, axis=0) * 100
    return dict(h=h, groups=len(shares), gap_pct=gap_pct, top_pct=top_pct)


def inspect_pool(enc, scorer, state, face_order, rng):
    from eval.algorithm.surrogate_face_befs import (
        _draw_uniform_single_face_pool,
        build_dpp_similarity_kernel,
        select_dpp_greedy_map,
    )
    from mdp.cy_state_record import two_face_restrictions

    initial = enc.initial_dna[state.key]
    draws = _draw_uniform_single_face_pool(initial, enc.bounds, {initial}, 128, rng)
    assert len(draws) == 128
    codebook = enc.metadata["face_triangulations"]
    edits = [(face_order[pos][0], codebook[face_order[pos][1]][v]) for pos, v, _ in draws]
    parent = two_face_restrictions(state.configuration, state.simplices)
    s, _, _, delta = scorer.score_single_face_mutations(state.configuration, parent, edits, emb_mode="delta")
    _, _, _, raw = scorer.score_single_face_mutations(state.configuration, parent, edits, emb_mode="raw")
    faces = np.array([f for f, _ in edits])
    valid = np.array([enc.decode(dna, state) is not None for _, _, dna in draws])
    result = {}
    for tag, mask in (("all", np.ones(len(draws), dtype=bool)), ("feasible", valid)):
        x, ids = s[mask], faces[mask]
        k = min(16, len(ids))
        i, j = np.triu_indices(len(ids), k=1)
        same = ids[i] == ids[j]
        stats = {"n": len(ids), "available": len(set(ids)), "greedy": len(set(ids[np.argsort(-x)[:k]]))}
        for label, vec in (("delta", delta[mask]), ("raw", raw[mask])):
            cos = (vec @ vec.T)[i, j]
            for group, values in (("same", cos[same]), ("cross", cos[~same])):
                stats[f"{label}_{group}"] = [float(values.sum()), len(values)]
            selected = select_dpp_greedy_map(x, build_dpp_similarity_kernel(vec), k, 1.0, rng)
            stats[label] = len(set(ids[selected]))
        result[tag] = stats
    return result


def measure():
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import canonical_simplices

    configure_cytools(worker=True)
    path = STUDY / "checkpoints/phase4"
    scorer = SurrogateEnsembleScorer([path / f"r2_v2_s{i}.pt" for i in range(3)], device="cpu")
    rows = load_cy_sample_rows(str(ROOT / "data/cy/favorable_25_30_v1/dev/h11_30.samples.jsonl"), max_rows=10)
    samples = []
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows,
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        for r, row in enumerate(rows):
            p = int(row["polytope_index"])
            starts = [s for s in col.initial_states if s.point_config_index == p][:2]
            enc = CyoptEncoding(starts, seed=100 + p, max_points=12, samples=1000)
            canon = {
                face: i for i, face in enumerate(canonical_simplices(starts[0].configuration.two_face_labels))
            }
            faces = enc.polytope.faces(2)
            order = [
                (canon[tuple(sorted(map(int, faces[f].labels)))], f)
                for f, options in enumerate(enc.metadata["face_triangulations"])
                if len(options) > 1
            ]
            for s, state in enumerate(starts):
                sample = inspect_pool(enc, scorer, state, order, np.random.default_rng(1000 * r + s))
                samples.append(dict(polytope=p, start=s, **sample))
                print(
                    r,
                    p,
                    s,
                    sample["feasible"]["n"],
                    sample["feasible"]["greedy"],
                    sample["feasible"]["delta"],
                    flush=True,
                )
    return summarize_pools(samples)


def summarize_pools(samples):
    """Average coverage over starts and cosine similarities over pairs within starts."""
    assert len(samples) == 20 and all(r["feasible"]["n"] >= 16 for r in samples)
    keys = ("n", "available", "greedy", "raw", "delta")
    pools = [
        dict(polytope=r["polytope"], start=r["start"], **{k: r["feasible"][k] for k in keys}) for r in samples
    ]
    cosines = {}
    for stage in ("all", "feasible"):
        cosines[stage] = {}
        for key in ("raw_same", "raw_cross", "delta_same", "delta_cross"):
            total, count = np.sum([r[stage][key] for r in samples], axis=0)
            cosines[stage][key] = total / count
    return dict(feasible_pools=pools, mean_cosines=cosines)


def draw_ranking(metrics, shares, *, models=None):
    fig, (a, b, c) = panels(["Calibration by scale", "Pairs below the parent", "Best child retained"])
    cal = metrics["value_calibration"]
    a.plot([6, 32], [6, 32], color=INK, lw=0.9, ls="--")
    for keys, color, label in [(["h20", "h25", "h30"], SLATE, "$h=20,25,30$"), (["h50"], RUST, "$h=50$")]:
        x, y = [np.concatenate([cal[k][name] for k in keys]) for name in ("yt_sample", "yp_sample")]
        a.scatter(x, y, c=color, s=2, alpha=0.5, edgecolors="none", label=label, rasterized=False)
    a.set(
        xlim=(6, 32),
        ylim=(6, 32),
        xticks=[10, 20, 30],
        yticks=[10, 20, 30],
        xlabel="Measured log volume",
        ylabel="Predicted log volume",
    )
    a.legend(
        loc="upper left", markerscale=3, handlelength=0.8, handletextpad=0.3, borderaxespad=0, labelspacing=0.2
    )
    g, t = np.array([[row["gap_pct"], row["top_pct"]] for row in shares]).T
    x = np.arange(len(shares))
    b.vlines(x, t, g, colors="#AEBAC6", lw=1.6)
    for y, color, marker in [(g, RUST, "o"), (t, TEAL, "s")]:
        b.scatter(x, y, color=color, s=20, marker=marker, zorder=3)
    b.text(0.9, 54, "Gap only", color=RUST, weight="bold", ha="center")
    b.text(0.9, 17, "Top-weighted", color=TEAL, weight="bold", ha="center")
    b.set(
        xticks=x,
        xticklabels=[row["h"] for row in shares],
        yticks=[0, 20, 40, 60, 80],
        xlim=(-0.4, 3.4),
        ylim=(0, 80),
        xlabel="Hodge number $h$",
        ylabel="Share of pair weight",
    )
    b.yaxis.set_major_formatter(PercentFormatter(100))
    models = models or [
        ("Random", "random"),
        ("MSE", "v2_raw_mse_s0"),
        ("Group MSE", "v2_std_mse_s0"),
        ("Gap only", "v2_pair_unif_s0"),
        ("Top-weighted", "v2_pair_top_s0"),
    ]
    c.grid(False)
    c.spines["left"].set_visible(False)
    c.set_position([0.689, 0.222, 0.303, 0.584])
    for index, (name, key) in enumerate(models):
        hit = metrics["h50_zeroshot"][key]["hit25_opt"]
        y = 4 - index
        color = [SLATE, INK, INK, RUST, TEAL][index]
        c.hlines(y, hit["ci_low"], hit["ci_high"], color=color, lw=1.5)
        c.scatter(hit["mean"], y, color=color, s=17, zorder=3)
        c.text(-0.063, y, name, fontsize=6.95, va="center", color=color)
        c.text(0.733, y, f'{hit["mean"]:.1%}', fontsize=6.9, color=color, va="center", ha="right")
    c.set(
        yticks=[], ylim=(-0.5, 4.5), xlim=(-0.07, 0.74), xticks=[0, 0.2, 0.4, 0.6], xlabel="Hit rate at $h=50$"
    )
    c.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "ranking")


def draw_batches(stats, *, paired_by_budget=None, xlabel="Evaluations at $h=35$"):
    fig, (a, b, c) = panels(["Faces in a batch of 16", "Similarity of edits", "DPP gain over greedy"])
    feasible = stats["feasible_pools"]
    coverage = np.array([[r[k] for k in ("greedy", "raw", "delta")] for r in feasible])
    print("Mean feasible coverage:", coverage.mean(0), "across", sum(r["n"] for r in feasible), "candidates")
    x = np.arange(3)
    for row in coverage:
        a.plot(x, row, color="#A7B6C5", lw=0.65, alpha=0.6)
    a.plot(x, coverage.mean(0), color=INK, lw=1.7, marker="o", ms=4.1, zorder=5)
    for i, avg in enumerate(coverage.mean(0)):
        a.text(
            i,
            avg + 1.25,
            f"{avg:.2f}",
            weight="bold",
            ha="center",
            color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.55),
        )
    a.set(
        xticks=x,
        xticklabels=["Greedy", "Raw DPP", "Edit DPP"],
        xlim=(-0.38, 2.38),
        ylim=(0, 14),
        yticks=[0, 4, 8, 12],
        ylabel="Distinct faces",
        xlabel="Selection rule",
    )
    for idx, (pair_type, label, color) in enumerate(
        [("same", "Same face", INK), ("cross", "Cross-face", TEAL)]
    ):
        means = [stats["mean_cosines"]["feasible"][f"{mode}_{pair_type}"] for mode in ("raw", "delta")]
        x = np.arange(2) + (idx - 0.5) * 0.39
        b.bar(x, means, width=0.34, color=color, label=label)
        for xi, val in zip(x, means):
            b.text(xi, val + 0.035, f"{val:.3f}", fontsize=6.55, color=color, ha="center")
    b.set(
        xticks=[0, 1],
        xticklabels=["Child", "Change"],
        xlim=(-0.51, 1.51),
        ylim=(0, 1.39),
        yticks=[0, 0.5, 1],
        ylabel="Mean cosine similarity",
        xlabel="Representation",
    )
    b.legend(
        loc="upper center", ncol=2, columnspacing=0.75, handlelength=0.7, handletextpad=0.35, borderaxespad=0.06
    )
    qs = [50, 100, 250, 500, 1000]
    if paired_by_budget is None:
        d = [differences(35, "r2_dpp_map", "r2_top_m", q) for q in qs]
    else:
        d = [paired_by_budget[q] for q in qs]
    y = np.array([v.mean() for v in d])
    cis = np.array(
        [
            np.percentile(np.random.default_rng(194).choice(v, (20000, len(v))).mean(axis=1), [2.5, 97.5])
            for v in d
        ]
    )
    c.axhline(0, ls="--", lw=0.9, color=INK)
    c.errorbar(
        range(len(qs)),
        y,
        yerr=np.abs(cis.T - y),
        fmt="o",
        ms=4,
        color=TEAL,
        ecolor=TEAL,
        capsize=2.6,
        elinewidth=1.1,
    )
    c.text(2, 1.09, "DPP leads", color=TEAL, ha="center", fontsize=6.9)
    c.text(3, -1.23, "Greedy leads", color=INK, ha="center", fontsize=6.9)
    c.set(
        xticks=range(len(qs)),
        xticklabels=qs,
        xlim=(-0.43, 4.48),
        ylim=(-1.5, 1.5),
        yticks=[-1, 0, 1],
        xlabel=xlabel,
        ylabel="Gain in best log volume",
    )
    save(fig, "batches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute", action="store_true", help="Refresh the statistics from local data and checkpoints."
    )
    args = parser.parse_args()
    data = RESULTS / "review_ablations"
    archive = data / "design_diagnostics.json"
    if args.recompute:
        stats = measure()
        stats["pair_weights"] = [weight_shares(h) for h in (20, 25, 30, 50)]
        archive.write_text(json.dumps(stats, indent=2) + "\n")
    else:
        stats = json.loads(archive.read_text())
    IMAGES.mkdir(exist_ok=True, parents=True)
    draw_moves(json.loads((data / "method_diagnostics.json").read_text()))
    draw_ranking(json.loads((data / "standard_ml_metrics.json").read_text()), stats["pair_weights"])
    draw_batches(stats)


if __name__ == "__main__":
    main()
