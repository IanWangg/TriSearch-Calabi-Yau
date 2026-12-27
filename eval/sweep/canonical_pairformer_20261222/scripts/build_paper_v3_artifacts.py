"""Master verification, aggregation, and plotting script for CYJump V3 (B=500, mean +- stderr)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import zipfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

REPO = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
V3_ROOT = REPO / "eval/sweep/canonical_pairformer_20261222/results"
OUT_DIR = V3_ROOT / "paper_v3_artifacts"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ("0", "50", "100", "250", "500")
SCALES = (30, 35, 50)
TASKS = ("volume", "axion", "mori", "wgc")
POOLED_SCALES = {
    "volume": (35, 50),
    "axion": (35, 50),
    "mori": (30, 35, 50),
    "wgc": (35, 50),
}
METHODS = ("cyjump", "uniform", "cyopt", "exact")


def _load_jsonl_algo(path: Path, algo: str) -> dict[tuple[int, int], dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["algorithm"] != algo:
            continue
        out[(int(r["polytope_index"]), int(r["start_index"]))] = r
    return out


def _curve_of(rec: dict, ck: str) -> float:
    if "curve_utility" in rec:
        return float(rec["curve_utility"][ck])
    if "curve" in rec:
        return float(rec["curve"][ck])
    return float(rec[f"u_{ck}"])


def load_all_runs() -> dict[tuple[str, int, str], dict[tuple[int, int], dict]]:
    """Load all 4 tasks x 3 scales x 4 methods (1,320 paired trajectories up to B=500)."""
    data: dict[tuple[str, int, str], dict[tuple[int, int], dict]] = {}

    # Archived Uniform Jump & Exact Score CSVs
    arch_per_start: dict[tuple[str, int, str], dict[tuple[int, int], dict]] = {}
    with (REPO / "paper/supplement/per_start.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            arch_per_start.setdefault((r["task"], int(r["h"]), r["method"]), {})[
                (int(r["polytope_index"]), int(r["start_index"]))
            ] = r

    exact_csv: dict[tuple[str, int], dict[tuple[int, int], dict]] = {}
    with (REPO / "paper/supplement/exact_runs.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            exact_csv.setdefault((r["task"], int(r["h"])), {})[
                (int(r["polytope_index"]), int(r["start_index"]))
            ] = r
    with (REPO / "paper/supplement/volume_repeats.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "exact_score" and int(r["replicate"]) == 0:
                exact_csv.setdefault(("volume", int(r["h"])), {})[
                    (int(r["polytope_index"]), int(r["start_index"]))
                ] = r

    cyopt_paths = {
        ("volume", 30): REPO / "eval/sweep/zero_shot_prior_20261124/results/concern1_test_h30/rollouts.jsonl",
        ("volume", 35): REPO / "eval/sweep/zero_shot_prior_20261124/results/concern1_ood_h35/rollouts.jsonl",
        ("volume", 50): REPO / "eval/sweep/zero_shot_prior_20261124/results/phase5_h50_p10s2/rollouts.jsonl",
        ("axion", 30): REPO / "eval/sweep/multi_objective_prior_20261129/results/max_lightest_axion_f/eval_test_h30/rollouts.jsonl",
        ("axion", 35): REPO / "eval/sweep/multi_objective_prior_20261129/results/max_lightest_axion_f/eval_ood_h35/rollouts.jsonl",
        ("axion", 50): REPO / "eval/sweep/multi_objective_prior_20261129/results/max_lightest_axion_f/eval_ood_h50/rollouts.jsonl",
        ("mori", 30): REPO / "eval/sweep/multi_objective_prior_20261129/results/min_mori_cap/eval_ood_h30/rollouts.jsonl",
        ("mori", 35): REPO / "eval/sweep/multi_objective_prior_20261129/results/min_mori_cap/eval_ood_h35/rollouts.jsonl",
        ("mori", 50): REPO / "eval/sweep/multi_objective_prior_20261129/results/min_mori_cap/eval_ood_h50/rollouts.jsonl",
    }

    # Volume, Axion, Mori
    for task in ("volume", "axion", "mori"):
        for h in SCALES:
            data[(task, h, "cyjump")] = _load_jsonl_algo(
                V3_ROOT / f"closed_loop_v3/{task}_h{h}/rollouts.jsonl", "v3_quota_r0"
            )
            data[(task, h, "uniform")] = arch_per_start[(task, h, "uniform")]
            data[(task, h, "cyopt")] = _load_jsonl_algo(cyopt_paths[(task, h)], "cyopt_ga_cached")
            if task == "volume" and h == 30:
                data[(task, h, "exact")] = _load_jsonl_algo(
                    V3_ROOT / "paper_v3_runs/volume_h30_exact_score/rollouts.jsonl", "exact_score_r0"
                )
            else:
                data[(task, h, "exact")] = exact_csv[(task, h)]

    # Axion WGC (all 3 scales)
    data[("wgc", 30, "cyjump")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h30_cyjump/rollouts.jsonl", "v3_r2_quota"
    )
    data[("wgc", 30, "uniform")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "face_mutation_befs"
    )
    data[("wgc", 30, "cyopt")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "cyopt_ga_cached"
    )
    data[("wgc", 30, "exact")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "exact_score_r0"
    )

    data[("wgc", 35, "cyjump")] = _load_jsonl_algo(
        V3_ROOT / "wgc_eval_h35_r2_v3/rollouts.jsonl", "v3_r2_quota"
    )
    data[("wgc", 35, "uniform")] = _load_jsonl_algo(
        REPO / "eval/sweep/wgc_gap_only_20261222/results/eval_ood_h35/rollouts.jsonl", "face_mutation_befs"
    )
    data[("wgc", 35, "cyopt")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h35_baselines/rollouts.jsonl", "cyopt_ga_cached"
    )
    data[("wgc", 35, "exact")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h35_baselines/rollouts.jsonl", "exact_score_r0"
    )

    data[("wgc", 50, "cyjump")] = _load_jsonl_algo(
        V3_ROOT / "wgc_eval_h50_r2_v3/rollouts.jsonl", "v3_r2_quota"
    )
    data[("wgc", 50, "uniform")] = _load_jsonl_algo(
        V3_ROOT / "wgc_eval_h50_uniform/rollouts.jsonl", "face_mutation_befs"
    )
    data[("wgc", 50, "cyopt")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h50_baselines/rollouts.jsonl", "cyopt_ga_cached"
    )
    data[("wgc", 50, "exact")] = _load_jsonl_algo(
        V3_ROOT / "paper_v3_runs/wgc_h50_baselines/rollouts.jsonl", "exact_score_r0"
    )

    # Strict alignment verification on all 12 cells x 4 methods
    total_traj = 0
    for task in TASKS:
        for h in SCALES:
            ref_keys = sorted(data[(task, h, "cyjump")].keys())
            for m in METHODS:
                m_keys = sorted(data[(task, h, m)].keys())
                assert m_keys == ref_keys, f"Key mismatch for {task} h={h} {m}: {len(m_keys)} vs {len(ref_keys)}"
                for k in ref_keys:
                    u0_ref = _curve_of(data[(task, h, "cyjump")][k], "0")
                    u0_m = _curve_of(data[(task, h, m)][k], "0")
                    assert abs(u0_ref - u0_m) < 1e-4, f"u0 mismatch {task} h={h} {m} {k}: {u0_ref} vs {u0_m}"
                total_traj += len(m_keys)
    print(f"[VERIFIED] All 12 cells x 4 methods aligned: {total_traj} trajectories (zero u0 mismatches).")
    return data


def _mean_se(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "stderr": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }


def summarize_group(
    data: dict,
    task: str,
    scales: tuple[int, ...],
) -> dict:
    keys = []
    for h in scales:
        for (p, s) in sorted(data[(task, h, "cyjump")].keys()):
            keys.append((h, p, s))
    polys = sorted({(h, p) for h, p, _ in keys})

    # Per-polytope best-known solution within B<=500 across the 4 paper methods
    u_star_500: dict[tuple[int, int], float] = {}
    for h, p in polys:
        vals = []
        for s in (0, 1):
            for m in METHODS:
                vals.append(_curve_of(data[(task, h, m)][(p, s)], "500"))
        u_star_500[(h, p)] = max(vals)

    out = {
        "task": task,
        "scales": list(scales),
        "n_polytopes": len(polys),
        "n_runs": len(keys),
        "checkpoints": {},
    }

    for ck in CHECKPOINTS:
        ck_out = {}
        for m in METHODS:
            raw_runs = [_curve_of(data[(task, h, m)][(p, s)], ck) for h, p, s in keys]
            u0_runs = [_curve_of(data[(task, h, m)][(p, s)], "0") for h, p, s in keys]
            gap_runs = [u_star_500[(h, p)] - r for (h, p, _), r in zip(keys, raw_runs)]
            clos_runs = [
                (r - u0) / max(u_star_500[(h, p)] - u0, 1e-9)
                for (h, p, _), r, u0 in zip(keys, raw_runs, u0_runs)
            ]
            # Polytope-averaged arrays as well (for reference & W/T/L)
            poly_raw = []
            for h, p in polys:
                poly_raw.append(float(np.mean([_curve_of(data[(task, h, m)][(p, s)], ck) for s in (0, 1)])))
            entry = {
                "raw": _mean_se(raw_runs),
                "emp_gap_500": _mean_se(gap_runs),
                "norm_closure_500": _mean_se(clos_runs),
                "gain_from_start": _mean_se([r - u0 for r, u0 in zip(raw_runs, u0_runs)]),
                "poly_raw": _mean_se(poly_raw),
            }
            if task == "mori":
                theo_runs = [(-r) - h for (h, _, _), r in zip(keys, raw_runs)]
                entry["theo_gap_mori"] = _mean_se(theo_runs)
            ck_out[m] = entry

        # Paired differences: CYJump minus each baseline (across runs AND across polytopes)
        paired = {}
        for base in ("uniform", "cyopt", "exact"):
            diffs_run = [
                _curve_of(data[(task, h, "cyjump")][(p, s)], ck)
                - _curve_of(data[(task, h, base)][(p, s)], ck)
                for h, p, s in keys
            ]
            diffs_poly = []
            for h, p in polys:
                d = np.mean([
                    _curve_of(data[(task, h, "cyjump")][(p, s)], ck)
                    - _curve_of(data[(task, h, base)][(p, s)], ck)
                    for s in (0, 1)
                ])
                diffs_poly.append(float(d))
            dp = np.asarray(diffs_poly)
            dr = np.asarray(diffs_run)
            paired[f"cyjump_vs_{base}"] = {
                "run": _mean_se(dr),
                "poly": _mean_se(dp),
                "poly_wtl": [int(np.sum(dp > 1e-9)), int(np.sum(np.abs(dp) <= 1e-9)), int(np.sum(dp < -1e-9))],
                "run_wtl": [int(np.sum(dr > 1e-9)), int(np.sum(np.abs(dr) <= 1e-9)), int(np.sum(dr < -1e-9))],
            }
        ck_out["paired"] = paired
        out["checkpoints"][ck] = ck_out
    return out


def plot_v3_quota_pool() -> dict:
    """Regenerate Figure 4 (quota_pool.pdf) using V3 Volume ensemble scores on h=35 p=0 s=0."""
    with zipfile.ZipFile(REPO / "eval/sweep/icml_revision_20261220/results/supplement/cyjump.zip") as zf:
        pool = json.loads(zf.read("cyjump/pool.json"))
    v3_res = json.loads((V3_ROOT / "paper_v3_runs/v3_quota_pool_h35_p0_s0.json").read_text())
    scores = v3_res["scores"]
    with (V3_ROOT / "closed_loop_v3/volume_h35/queries/v3_quota_r0/p0_s0.jsonl").open() as f:
        next(f)
        selected = [tuple(json.loads(next(f))["dna"]) for _ in range(16)]

    ids = sorted((i for i, c in enumerate(pool["candidates"]) if c["feasible"]), key=lambda i: -scores[i])
    faces, points = [], []
    for i in ids:
        row = pool["candidates"][i]
        face = row["face"]
        dna = tuple(row["dna"])
        points.append(dict(
            rank=len(points) + 1,
            face=face,
            score=scores[i],
            tier=faces.count(face) + 1,
            chosen=selected.index(dna) + 1 if dna in selected else 0,
        ))
        faces.append(face)
    labels = list(dict.fromkeys(faces))
    top16_faces = faces[:16]
    n_top16_unique = len(set(top16_faces))
    top_face_cnt = max(top16_faces.count(f) for f in set(top16_faces))
    assert len(points) == 94 and len(labels) == 12
    assert [p["chosen"] for p in sorted(points, key=lambda p: (p["tier"], p["rank"]))[:16]] == list(range(1, 17))

    with (OUT_DIR / "quota_pool_v3.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(points[0]))
        w.writeheader()
        w.writerows(points)

    ink, gray, blue, rust = "#182F47", "#B2BFCC", "#17698A", "#BE562E"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "axes.labelcolor": ink, "text.color": ink,
        "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42, "font.size": 10,
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.091, right=.989, top=.79, bottom=.188, wspace=.11)
    subs = [
        f"{top_face_cnt} of 16 edits on one face ({n_top16_unique}/12 faces)",
        "12 first choices and 4 second choices (12/12 faces)",
    ]
    for ax, j, title, sub in zip(axes, range(2), ["(a)  Top 16", "(b)  Face Quota"], subs):
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=23)
        ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=9.5, color="#41586E")
        for y in range(12):
            ax.axhline(y, color="#E7ECF2", lw=.8, zorder=0)
        for p in points:
            pick = p["chosen"] if j else p["rank"] <= 16
            second = j and p["tier"] == 2
            ax.scatter(
                p["rank"], labels.index(p["face"]), s=(34 if pick else 15),
                color=(rust if second else blue) if pick else gray,
                marker="D" if pick and second else "o", zorder=3 if pick else 2,
                edgecolors="white", linewidth=.35,
            )
        ax.set_xlim(-1, 96)
        ax.set_ylim(11.65, -.65)
        ax.set_xticks([1, 16, 32, 48, 64, 80, 94])
        ax.set_yticks(range(12), labels)
        ax.set_xlabel("Score rank among feasible edits")
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Face index")
    fig.legend(
        handles=[
            Line2D([0], [0], linestyle="", marker=m, markersize=5.8, color=c, label=l)
            for m, c, l in [("o", gray, "Unselected"), ("o", blue, "Selected"), ("D", rust, "Selected on second pass")]
        ],
        loc="upper right", bbox_to_anchor=(1, .995), ncol=3, frameon=False,
        fontsize=9, handletextpad=.15, columnspacing=1.1,
    )
    fig.savefig(FIG_DIR / "quota_pool.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    return {"n_feasible": len(points), "n_faces": len(labels), "top16_unique": n_top16_unique, "top_face_cnt": top_face_cnt}


def plot_search_curves_4tasks(summary: dict) -> None:
    """Plot B=500 search curves (mean +- cross-run stderr) across all 4 tasks x 3 scales."""
    ink = "#182F47"
    colors = dict(cyjump="#17698A", uniform="#BE562E", cyopt="#2E8B57", exact="#8557A1")
    markers = dict(cyjump="o", uniform="s", cyopt="^", exact="D")
    names = dict(cyjump="CYJump", uniform="Uniform Jump", cyopt="CYOpt", exact="Exact Score")
    ylabels = {
        "volume": r"Best $\ln \mathcal{V}_{\cup}$",
        "axion": r"Best $\ln(f_{\min}/M_{\mathrm{Pl}})$",
        "mori": r"Best $-N_{\mathrm{Mori}}$",
        "wgc": r"Best $\ln(f_{\min} S_{\min}/M_{\mathrm{Pl}})$",
    }
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.labelcolor": ink, "text.color": ink, "axes.titlecolor": ink,
        "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
        "axes.formatter.useoffset": False,
    })

    def _draw_panel_group(tasks_sub: tuple[str, ...], fname: str) -> None:
        nrows = len(tasks_sub)
        fig, axes = plt.subplots(nrows, 3, figsize=(9.8, 2.75 * nrows + 0.55), squeeze=False)
        fig.subplots_adjust(left=.095, right=.985, top=1 - 0.52 / fig.get_figheight(),
                            bottom=0.52 / fig.get_figheight(), wspace=.28, hspace=.36)
        qs = [int(c) for c in CHECKPOINTS]
        x = np.sqrt(qs)
        for i, task in enumerate(tasks_sub):
            for j, h in enumerate(SCALES):
                ax = axes[i, j]
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(length=0, labelsize=8.5)
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#E2E8EF", lw=.8)
                ax.set_xticks(x, [str(q) for q in qs])
                ax.set_xlim(-0.04 * x[-1], 1.04 * x[-1])
                blk = summary[task][f"h{h}"]
                ax.set_title(f"({chr(97 + 3 * i + j)})   $h={h}$", loc="left", fontweight="bold", fontsize=10.5)
                for m in ("exact", "cyopt", "uniform", "cyjump"):
                    means = np.array([blk["checkpoints"][c][m]["raw"]["mean"] for c in CHECKPOINTS])
                    ses = np.array([blk["checkpoints"][c][m]["raw"]["stderr"] for c in CHECKPOINTS])
                    lw = 2.1 if m == "cyjump" else 1.55
                    z = 5 if m == "cyjump" else 3
                    ax.fill_between(x, means - ses, means + ses, color=colors[m], alpha=0.14 if m == "cyjump" else 0.08, lw=0)
                    ax.plot(
                        x, means, color=colors[m], marker=markers[m], lw=lw, markersize=4.6,
                        markeredgecolor="white", markeredgewidth=.55, label=names[m], zorder=z,
                    )
                if j == 0:
                    ax.set_ylabel(ylabels[task])
        handles = [
            Line2D([], [], color=colors[m], marker=markers[m], lw=2.0 if m == "cyjump" else 1.5,
                   ms=5.2, markeredgecolor="white", markeredgewidth=.5, label=names[m])
            for m in ("cyjump", "uniform", "cyopt", "exact")
        ]
        fig.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.005))
        fig.supxlabel("Objective queries (square-root scale; shaded bands show $\\pm$1 cross-run standard error)",
                      fontsize=9.8, x=.535, y=.015)
        fig.savefig(FIG_DIR / fname, bbox_inches="tight", pad_inches=.045)
        plt.close(fig)

    _draw_panel_group(("volume", "axion"), "search_curves_vol_axion.pdf")
    _draw_panel_group(("mori", "wgc"), "search_curves_mori_wgc.pdf")


def main() -> None:
    data = load_all_runs()
    summary = {}
    for task in TASKS:
        t_out = {}
        for h in SCALES:
            t_out[f"h{h}"] = summarize_group(data, task, (h,))
        t_out["pooled_ood"] = summarize_group(data, task, POOLED_SCALES[task])
        summary[task] = t_out

    pool_info = plot_v3_quota_pool()
    plot_search_curves_4tasks(summary)
    summary["quota_pool_v3"] = pool_info
    (OUT_DIR / "master_summary_b500.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SAVED]", OUT_DIR / "master_summary_b500.json")
    print("[QUOTA POOL V3]", pool_info)

    # Print crisp 4-task summary table at B=500 (Raw & Norm Closure & EmpGap)
    print("\n=== MASTER B=500 SUMMARY (u*_best within B<=500) ===")
    for task in TASKS:
        print(f"\n--- {task.upper()} ---")
        for lbl in ("h30", "h35", "h50", "pooled_ood"):
            blk = summary[task][lbl]
            c500 = blk["checkpoints"]["500"]
            parts = []
            for m in METHODS:
                rm, rs = c500[m]["raw"]["mean"], c500[m]["raw"]["stderr"]
                cm, cs = 100 * c500[m]["norm_closure_500"]["mean"], 100 * c500[m]["norm_closure_500"]["stderr"]
                parts.append(f"{m}={rm:7.3f}±{rs:.3f} ({cm:4.1f}±{cs:.1f}%)")
            print(f"  {lbl:10s} (N={blk['n_runs']:2d}): " + " | ".join(parts))


if __name__ == "__main__":
    main()
