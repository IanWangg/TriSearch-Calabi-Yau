"""Plot paired volume, axion and Mori results without new objective calls."""
import argparse
from pathlib import Path
from collections import defaultdict

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from collect_results import ROOT, CHECKPOINTS, paired_stats, read, write, key

PANEL = ROOT / "results/supplement"
EXACT = ROOT.parent / "exact_score_20261221/results/supplement"
OUT = ROOT / "plots"
SCALES = [30, 35, 50]
LABEL = {"volume": r"Best $\ln \mathcal{V}_{\cup}$",
         "axion": r"Best $\ln(f_{\min}/M_{\mathrm{Pl}})$",
         "mori": r"Best $-N_{\mathrm{Mori}}$"}
NAMES = {"uniform": "Uniform Jump", "quota": "Face Quota", "exact_score": "Exact Score"}
INK, TEAL = "#182F47", "#007A79"
COLOR = dict(uniform="#BE562E", quota="#17698A", exact_score="#8557A1")
MARK = dict(uniform="s", quota="o", exact_score="D")
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.formatter.useoffset": False})


def setup(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8EF", lw=.8)


def time_and_effects(panel, exact):
    data = defaultdict(dict)
    for row in panel:
        if int(row["shared"]):
            h, p, i = key(row)
            data[row["task"], h, row["method"]][p, i] = row
    if exact:
        for r in read(EXACT/"exact_runs.csv"):
            if int(r["shared"]):
                h, p, i = key(r)
                group = data[r["task"], h, "exact_score"]
                assert (p, i) not in group
                assert r["seed"] == data[r["task"], h, "quota"][p, i]["seed"]
                group[p, i] = r
        times = {key(r): r["wall_sec"] for r in read(EXACT/"pools.csv") if r["replicate"] == "0"}
        for r in read(EXACT/"volume_repeats.csv"):
            h, p, i = key(r)
            if r["replicate"] == "0" and (p, i) in data["volume", h, "quota"]:
                if r["method"] == "quota":
                    assert float(r["u_1000"]) == float(data["volume", h, "quota"][p, i]["u_1000"])
                else:
                    data["volume", h, "exact_score"][p, i] = dict(r, wall_sec=times[h, p, i], score_sec=0)
    timing, effects = [], []
    for task in LABEL:
        if not any(k[0] == task for k in data):
            continue
        budget = 500 if task == "mori" else 1000
        for h in SCALES:
            keys = sorted(data[task, h, "quota"])
            assert len(keys) == 20
            assert all(keys[j][0] == keys[j+1][0] for j in range(0, 20, 2))
            group, vals = [], {}
            for method in NAMES:
                if (task, h, method) not in data:
                    continue
                rows = data[task, h, method]
                assert keys == sorted(rows)
                means = lambda col: np.array([float(rows[k][col]) for k in keys]).reshape(10, 2).mean(1)
                group.append(dict(task=task, h=h, method=method, runs=len(keys), budget=budget,
                                  minutes=means("wall_sec").mean()/60,
                                  score_sec=means("score_sec").mean(), utility=means(f"u_{budget}").mean()))
                for q in CHECKPOINTS:
                    if q <= budget:
                        vals[method, q] = means(f"u_{q}")
            if exact:
                assert len(group) == (2 if task == "volume" and h == 30 else 3)
            for a in group:
                a["frontier"] = int(not any(
                    b["minutes"] <= a["minutes"] and b["utility"] >= a["utility"] and
                    (b["minutes"] < a["minutes"] or b["utility"] > a["utility"]) for b in group))
            timing.extend(group)
            for q in CHECKPOINTS:
                if q <= budget:
                    a, b = vals["quota", q], vals["uniform", q]
                    effects.append(dict(task=task, h=h, queries=q, quota=a.mean(), uniform=b.mean(),
                                        **paired_stats(a-b)))
    return timing, effects


def learning_curves(tasks, stats, filename):
    fig = plt.figure(figsize=(9.8, 3.6*len(tasks)+.25))
    grid = fig.add_gridspec(len(tasks), 3, left=.092, right=.985, top=1-.53/fig.get_figheight(),
                            bottom=.49/fig.get_figheight(), wspace=.31, hspace=.31)
    for i, task in enumerate(tasks):
        for j, h in enumerate(SCALES):
            cell = grid[i, j].subgridspec(2, 1, height_ratios=[1.75, 1], hspace=.16)
            ax, delta = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
            rows = [r for r in stats if r["task"] == task and r["h"] == h]
            get = lambda name: np.array([r[name] for r in rows])
            x = np.sqrt(get("queries"))
            for a in ax, delta:
                setup(a)
                a.set_xticks(x, [str(q) for q in get("queries")])
                a.tick_params(axis="x", labelsize=8.5)
                a.set_xlim(-.04*x[-1], 1.04*x[-1])
            if task != "mori":
                delta.get_xticklabels()[1].set_ha("right")
            ax.tick_params(labelbottom=False)
            ax.set_title(f"({chr(97+3*i+j)})   "+r"$h="+str(h)+"$", loc="left", fontweight="bold", fontsize=11)
            for method in ["uniform", "quota"]:
                ax.plot(x, get(method), color=COLOR[method], marker=MARK[method], lw=1.8,
                        markersize=5, markeredgecolor="white", markeredgewidth=.6, label=NAMES[method])
            delta.yaxis.set_major_locator(MaxNLocator(3))
            delta.axhline(0, color=INK, ls=(0,(3,3)), lw=.9)
            delta.fill_between(x, get("lower"), get("upper"), color=TEAL, lw=0, alpha=.16)
            delta.plot(x, get("mean"), color=TEAL, marker="o", markersize=3.2, lw=1.45)
            if j == 0:
                ax.set_ylabel(LABEL[task])
                delta.set_ylabel("Gain")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles+[Line2D([], [], color=TEAL, marker="o", ms=4)], names+["Paired gain (95% CI)"],
               frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.53, 1.003))
    fig.supxlabel("Objective queries (square-root scale)", fontsize=10.5, x=.535, y=.02)
    fig.savefig(OUT/filename, bbox_inches="tight", pad_inches=.045)
    plt.close(fig)


def pareto(times):
    fig, axes = plt.subplots(3, 3, figsize=(9.8, 6.85))
    fig.subplots_adjust(left=.095, right=.982, top=.896, bottom=.086, wspace=.35, hspace=.48)
    for i, task in enumerate(LABEL):
        for j, h in enumerate(SCALES):
            ax = axes[i,j]
            setup(ax)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            group = sorted((r for r in times if r["task"] == task and r["h"] == h),
                           key=lambda r: r["minutes"])
            front = [r for r in group if r["frontier"]]
            ax.set_title(f"({chr(97+3*i+j)})   "+r"$h="+str(h)+"$", loc="left", fontweight="bold", fontsize=10.8)
            for r in group:
                method = r["method"]
                ax.scatter(r["minutes"], r["utility"], s=58, linewidths=1.6, marker=MARK[method],
                           facecolors=COLOR[method] if r["frontier"] else "white", edgecolors=COLOR[method], zorder=3)
            ax.margins(x=.13, y=.20)
            ax.set_xlim(ax.get_xlim())
            end = ax.get_xlim()[-1]
            ax.step([r["minutes"] for r in front]+[end], [r["utility"] for r in front]+[front[-1]["utility"]],
                    where="post", color="#536B7F", lw=1.4, zorder=2)
            ax.set_xlim(right=end)
            if j == 0:
                ax.set_ylabel(LABEL[task])
    legend = [Line2D([], [], color=COLOR[m], marker=MARK[m], linestyle="", ms=7, label=NAMES[m])
              for m in NAMES]
    legend.append(Line2D([], [], color="#536B7F", lw=1.5, label="Pareto frontier"))
    fig.legend(handles=legend, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.53, 1.001),
               handlelength=1.5, handletextpad=.4, columnspacing=1.7)
    fig.supxlabel("Mean wall-clock time per search (minutes)", fontsize=10.5, x=.537, y=.012)
    fig.savefig(OUT/"quota_pareto.pdf", bbox_inches="tight", pad_inches=.045)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-preview", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    panel = read((args.volume_preview or PANEL)/"per_start.csv")
    times, stats = time_and_effects(panel, not args.volume_preview)
    if args.volume_preview:
        OUT = args.volume_preview
    learning_curves(["volume"], stats, "quota_volume.pdf")
    if not args.volume_preview:
        learning_curves(["axion", "mori"], stats, "quota_other.pdf")
        pareto(times)
        write(PANEL/"frontier.csv", times)
        write(PANEL/"shared.csv", stats)
