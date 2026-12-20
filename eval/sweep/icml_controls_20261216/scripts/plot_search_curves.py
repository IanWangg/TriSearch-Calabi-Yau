"""Regenerate manuscript Figures 2, 5 and 6 from paired runs or the saved plotting data."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
PRIOR = STUDY.parent / "zero_shot_prior_20261124"
ANALYSIS = STUDY / "results" / "analysis"
PLOTS = STUDY / "plots"
DATA = ANALYSIS / "search_figures.json"
sys.path.insert(0, str(PRIOR / "scripts"))
import plot_design_diagnostics as diag
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

SCALES = (30, 35, 50)
MAIN = ("dpp", "random_pool", "uniform", "cached")
TASKS = ("volume", "axion", "mori")


def balanced_panels():
    """Use the intersection of starting states across all tasks at each scale."""
    groups = {(h, t, m): {} for h in SCALES for t in TASKS for m in MAIN}
    with (ANALYSIS / "observations.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["method"] not in MAIN:
                continue
            rows = groups[int(r["h"]), r["task"], r["method"]]
            key = (int(r["polytope_index"]), int(r["start_index"]))
            assert key not in rows
            rows[key] = r

    panels = {task: {} for task in TASKS}
    for h in SCALES:
        # Require each full task to be paired before taking the cross-task intersection.
        for task in TASKS:
            ref = groups[h, task, "dpp"]
            assert all(groups[h, task, m].keys() == ref.keys() for m in MAIN)
            assert sorted(ref) == [(p, j) for p in sorted({p for p, _ in ref}) for j in (0, 1)]
        shared = set.intersection(*(set(groups[h, t, "dpp"]) for t in TASKS))
        ids = sorted({p for p, _ in shared})
        keys = [(p, j) for p in ids for j in (0, 1)]
        assert len(ids) == 10 and sorted(shared) == keys
        for task in TASKS:
            budget = 500 if task == "mori" else 1000
            qs = [q for q in (0, 50, 100, 250, 500, 1000) if q <= budget]
            curves = {}
            for method in MAIN:
                records = [groups[h, task, method][k] for k in keys]
                assert all(int(r["budget"]) == budget for r in records)
                values = np.array([[float(r[f"u_{q}"]) for q in qs] for r in records])
                assert np.isfinite(values).all() and np.all(np.diff(values, axis=1) >= 0)
                if method == "dpp":
                    initial = values[:, 0].copy()
                else:
                    np.testing.assert_allclose(values[:, 0], initial, atol=1e-8, rtol=0)
                # Resample polytopes with both starts, using the original checkpoint seeds.
                per_poly = values.reshape(len(ids), 2, len(qs)).mean(axis=1)
                if task == "mori":
                    per_poly *= -1
                limits = []
                for j, q in enumerate(qs):
                    sample = np.random.default_rng(q).choice(per_poly[:, j], (2000, len(ids)))
                    limits.append(np.percentile(sample.mean(axis=1), [2.5, 97.5]))
                lo, hi = np.array(limits).T
                curves[method] = dict(mean=per_poly.mean(axis=0).tolist(), ci_low=lo.tolist(), ci_high=hi.tolist())
            runs = len(keys) * len(curves)
            assert len(keys) == 20 and runs == 80
            panels[task][str(h)] = dict(polytope_indices=ids, polytopes=len(ids), starts_per_polytope=2,
                                        paired_starts=len(keys), runs=runs, queries=qs, curves=curves)
            print(f"{task} h={h}   {len(keys)} paired starts x {len(curves)} methods = {runs} runs")
    return panels


def read_panels():
    # Figure 2c compares moves on the full volume splits independently of Figures 5 and 6.
    differences = {str(h): diag.differences(h, "face_mutation_befs", "best_first", 1000).tolist()
                   for h in (30, 35)}
    info = json.loads((PRIOR / "results/review_ablations/method_diagnostics.json").read_text())
    path = info["flip_valley"]["valley_example"]["path_lnV"]
    move_info = dict(flip_valley={"valley_example": {"path_lnV": path}}, multiface_regularity=info["multiface_regularity"])
    return dict(panels=balanced_panels(), jump_gains=differences, moves=move_info)


# Keep the four methods and their symbols consistent across every task.
STYLE = {
    "dpp": ("CYJump", diag.TEAL, "-", "o", 1.55),
    "random_pool": ("Random Pool", "#315FA3", (0, (4.4, 1.55)), "s", 1.10),
    "uniform": ("Uniform Jump", diag.RUST, (0, (2, 1.45)), "^", 1.10),
    "cached": ("CYOpt (cached)", "#794B8F", (0, (4, 1.4, 1, 1.4)), "D", 1.05),
}
AXES = {
    "volume": ("Log volume ↑", [(9, 22, 3), (10, 26, 4), (11, 31, 4)]),
    "axion": ("Log axion decay constant ↑", [(-9.9, -6.2, 1), (-11.5, -7.1, 1), (-12, -7.7, 1)]),
    "mori": ("Mori ray count ↓", [(28, 77, 10), (32, 86, 10), (47, 132, 20)]),
}


def line_style(method, small=False):
    _, color, pattern, marker, width = STYLE[method]
    return dict(color=color, lw=width*(0.78 if small else 1), ls=pattern, marker=marker,
                ms=(3.3 if method == "dpp" else 3.0)*(0.78 if small else 1),
                mew=0.32, mec="white", solid_capstyle="round", dash_capstyle="butt")


def panel(ax, group, task, col, letter):
    q = np.array(group["queries"])
    curves = group["curves"]
    is_mori = task == "mori"
    bottom = .49 if is_mori else .125
    z = ax.inset_axes([.455, bottom, .50, .352 if is_mori else .325], zorder=9)
    label, limits = AXES[task]
    ymin, ymax, stride = limits[col]
    assert tuple(curves) == MAIN and group["paired_starts"] == 20 and group["runs"] == 80
    for method in reversed(curves):
        series = curves[method]
        assert ymin < min(series["ci_low"]) and ymax > max(series["ci_high"])
        ax.fill_between(q, series["ci_low"], series["ci_high"], color=STYLE[method][1],
                        alpha=.085, lw=0, zorder=1)
        ax.plot(q, series["mean"], **line_style(method))
        z.plot(q[-3:], series["mean"][-3:], **line_style(method, small=True))
    z.margins(x=.055, y=.11)
    z.set_xticks(q[-3:])
    z.locator_params(axis="y", nbins=2, min_n_ticks=2)
    z.tick_params(axis="both", labelsize=5.5, pad=1.6)
    z.grid(axis="y", lw=.39, color=diag.GRID)
    for tick in z.get_yticklabels():
        tick.set_bbox(dict(facecolor="white", edgecolor="none", pad=.45))
    z.patch.set_facecolor("#F6F9FA")
    for side in ("top", "right"):
        z.spines[side].set_visible(True)
        z.spines[side].set_color(diag.GRID)
    axis_title = f"({letter})   $h={SCALES[col]}$  ·  {group['polytopes']} polytopes"
    ax.text(.5, 1.165, axis_title, ha="center", va="center", transform=ax.transAxes,
            fontsize=8.35, weight="bold")
    ax.text(.5, 1.058, f"{group['paired_starts']} runs per method  ·  {group['runs']} total",
            ha="center", va="center", transform=ax.transAxes, color="#435D79", fontsize=7.05)
    ax.set(xlim=(-q[-1]*.027, q[-1]*1.035), ylim=(ymin, ymax),
           yticks=np.arange(np.ceil(ymin/stride)*stride, ymax, stride),
           xticks=[0, 100, 250, 500] if is_mori else [0, 250, 500, 1000])
    ax.tick_params(axis="both", labelsize=6.65, pad=2)
    ax.set_xlabel("Objective evaluations", labelpad=2)
    if col == 0:
        ax.set_ylabel(label, labelpad=2.5)
    ax.grid(axis="y", color=diag.GRID, lw=.52)
    ax.set_axisbelow(True)


def draw(panels, tasks, filename):
    rows = len(tasks)
    fig, axes = plt.subplots(rows, 3, squeeze=False, figsize=(6.48, 2.19 if rows == 1 else 4.08))
    fig.subplots_adjust(left=.071, right=.977, bottom=.167 if rows == 1 else .087,
                        top=.727 if rows == 1 else .857, wspace=.29, hspace=.57)
    for row, task in enumerate(tasks):
        for col, h in enumerate(SCALES):
            panel(axes[row, col], panels[task][str(h)], task, col, chr(97 + 3*row + col))
    methods = list(panels[tasks[0]]["30"]["curves"])
    handles = [Line2D([], [], label=STYLE[m][0], **line_style(m)) for m in methods]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995), ncol=len(methods),
               borderaxespad=0, handletextpad=.4, handlelength=2.05, columnspacing=1.1, fontsize=6.95)
    fig.savefig(PLOTS / f"{filename}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use the validated plotting data.")
    args = parser.parse_args()
    if not args.plot_only:
        DATA.write_text(json.dumps(read_panels(), indent=2, allow_nan=False) + "\n")
    data = json.loads(DATA.read_text())
    PLOTS.mkdir(parents=True, exist_ok=True)
    diag.IMAGES = PLOTS
    diag.draw_moves(data["moves"], jump_gains={int(k): v for k, v in data["jump_gains"].items()},
                    name="search_wins")
    draw(data["panels"], ["volume"], "volume_paired")
    draw(data["panels"], ["axion", "mori"], "objectives_paired")


if __name__ == "__main__":
    main()
