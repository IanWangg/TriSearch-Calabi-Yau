"""Master single-model verification, aggregation, LaTeX table, and figure generator for CYJump (B=500, mean +- SE)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import zipfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

REPO = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
STUDY = REPO / "eval/sweep/canonical_pairformer_20261222"
V3_ROOT = STUDY / "results"
SM_ROOT = V3_ROOT / "single_model_v1"
ART_DIR = SM_ROOT / "paper_artifacts"
FIG_DIR = ART_DIR / "figures"
PAPER_IMG = REPO / "paper/images"
PAPER_SUP = REPO / "paper/supplement"

ART_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ("0", "50", "100", "250", "500")
TASKS = ("volume", "axion", "mori", "wgc")
TASK_SCALES = {
    "volume": (30, 35, 50),
    "axion": (30, 35, 50),
    "mori": (30, 35, 50),
    "wgc": (30, 35, 50, 60),
}
POOLED_SCALES = {
    "volume": (35, 50),
    "axion": (35, 50),
    "mori": (30, 35, 50),
    "wgc": (35, 50, 60),
}
TASK_LABELS = {
    "volume": "Volume",
    "axion": "Axion",
    "mori": "Mori",
    "wgc": "Axion WGC",
}

INK = "#192F4C"
TEAL = "#007871"
RUST = "#B74C1F"
SLATE = "#58738E"
GRID = "#DDE4EB"


def _load_jsonl_algo(paths: Path | list[Path], algo: str) -> dict[tuple[int, int], dict]:
    if isinstance(paths, Path):
        paths = [paths]
    out: dict[tuple[int, int], dict] = {}
    for path in paths:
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


def _mean_se(arr: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "stderr": float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0,
        "median": float(np.median(a)) if len(a) > 0 else 0.0,
        "n": int(len(a)),
    }


def load_all_single_model_runs() -> dict[tuple[str, int, str], dict[tuple[int, int], dict]]:
    """Load all 4 tasks x scales (including WGC h=50 30p and h=60 30p) for single-model CYJump and baselines."""
    data: dict[tuple[str, int, str], dict[tuple[int, int], dict]] = {}

    arch_per_start: dict[tuple[str, int, str], dict[tuple[int, int], dict]] = {}
    with (PAPER_SUP / "per_start.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            arch_per_start.setdefault((r["task"], int(r["h"]), r["method"]), {})[
                (int(r["polytope_index"]), int(r["start_index"]))
            ] = r

    exact_csv: dict[tuple[str, int], dict[tuple[int, int], dict]] = {}
    with (PAPER_SUP / "exact_runs.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            exact_csv.setdefault((r["task"], int(r["h"])), {})[
                (int(r["polytope_index"]), int(r["start_index"]))
            ] = r
    with (PAPER_SUP / "volume_repeats.csv").open(encoding="utf-8") as f:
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

    # Volume, Axion, Mori (h = 30, 35, 50)
    for task in ("volume", "axion", "mori"):
        for h in (30, 35, 50):
            sm_path = (
                SM_ROOT / f"{task}_h50/rollouts.jsonl"
                if h == 50
                else SM_ROOT / f"{task}_h{h}_v3_s0/rollouts.jsonl"
            )
            data[(task, h, "cyjump")] = _load_jsonl_algo(sm_path, "v3_s0")
            data[(task, h, "uniform")] = arch_per_start[(task, h, "uniform")]
            data[(task, h, "cyopt")] = _load_jsonl_algo(cyopt_paths[(task, h)], "cyopt_ga_cached")
            if task == "volume" and h == 30:
                data[(task, h, "exact")] = _load_jsonl_algo(
                    V3_ROOT / "paper_v3_runs/volume_h30_exact_score/rollouts.jsonl", "exact_score_r0"
                )
            else:
                data[(task, h, "exact")] = exact_csv[(task, h)]

    # Axion WGC h=30 (15p)
    data[("wgc", 30, "cyjump")] = _load_jsonl_algo(SM_ROOT / "wgc_h30_v3_s0/rollouts.jsonl", "v3_s0")
    data[("wgc", 30, "uniform")] = _load_jsonl_algo(V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "face_mutation_befs")
    data[("wgc", 30, "cyopt")] = _load_jsonl_algo(V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "cyopt_ga_cached")
    data[("wgc", 30, "exact")] = _load_jsonl_algo(V3_ROOT / "paper_v3_runs/wgc_h30_baselines/rollouts.jsonl", "exact_score_r0")

    # Axion WGC h=35 (20p)
    data[("wgc", 35, "cyjump")] = _load_jsonl_algo(SM_ROOT / "wgc_h35_v3_s0/rollouts.jsonl", "v3_s0")
    data[("wgc", 35, "uniform")] = _load_jsonl_algo(
        REPO / "eval/sweep/wgc_gap_only_20261222/results/eval_ood_h35/rollouts.jsonl", "face_mutation_befs"
    )
    data[("wgc", 35, "cyopt")] = _load_jsonl_algo(V3_ROOT / "paper_v3_runs/wgc_h35_baselines/rollouts.jsonl", "cyopt_ga_cached")
    data[("wgc", 35, "exact")] = _load_jsonl_algo(V3_ROOT / "paper_v3_runs/wgc_h35_baselines/rollouts.jsonl", "exact_score_r0")

    # Axion WGC h=50 (full 30p = orig10 + extra20, 60 paired runs)
    data[("wgc", 50, "cyjump")] = _load_jsonl_algo(
        [SM_ROOT / "wgc_h50_orig10_v3_s0/rollouts.jsonl", SM_ROOT / "wgc_h50_extra20_v3_s0/rollouts.jsonl"],
        "v3_s0",
    )
    data[("wgc", 50, "uniform")] = _load_jsonl_algo(
        [V3_ROOT / "wgc_eval_h50_uniform/rollouts.jsonl", V3_ROOT / "large_scale_wgc/wgc_h50_extra20_baselines/rollouts.jsonl"],
        "face_mutation_befs",
    )
    data[("wgc", 50, "cyopt")] = _load_jsonl_algo(
        [V3_ROOT / "paper_v3_runs/wgc_h50_baselines/rollouts.jsonl", V3_ROOT / "large_scale_wgc/wgc_h50_extra20_baselines/rollouts.jsonl"],
        "cyopt_ga_cached",
    )
    data[("wgc", 50, "exact")] = _load_jsonl_algo(
        [V3_ROOT / "paper_v3_runs/wgc_h50_baselines/rollouts.jsonl", V3_ROOT / "large_scale_wgc/wgc_h50_extra20_baselines/rollouts.jsonl"],
        "exact_score_r0",
    )

    # Axion WGC h=60 (full 30p = p0..9 + extra20, 60 paired runs; exact on p0..9 = 20 runs)
    data[("wgc", 60, "cyjump")] = _load_jsonl_algo(
        [SM_ROOT / "wgc_h60/rollouts.jsonl", SM_ROOT / "wgc_h60_extra20_v3_s0/rollouts.jsonl"],
        "v3_s0",
    )
    data[("wgc", 60, "uniform")] = _load_jsonl_algo(
        [V3_ROOT / "large_scale_wgc/wgc_h60_baselines/rollouts.jsonl", SM_ROOT / "wgc_h60_extra20_baselines/rollouts.jsonl"],
        "face_mutation_befs",
    )
    data[("wgc", 60, "cyopt")] = _load_jsonl_algo(
        [V3_ROOT / "large_scale_wgc/wgc_h60_baselines/rollouts.jsonl", SM_ROOT / "wgc_h60_extra20_baselines/rollouts.jsonl"],
        "cyopt_ga_cached",
    )
    data[("wgc", 60, "exact")] = _load_jsonl_algo(
        V3_ROOT / "large_scale_wgc/wgc_h60_baselines/rollouts.jsonl", "exact_score_r0"
    )

    # Strict alignment verification
    total_traj = 0
    for task in TASKS:
        for h in TASK_SCALES[task]:
            ref_keys = sorted(data[(task, h, "cyjump")].keys())
            assert ref_keys, f"Empty cyjump for {task} h={h}"
            for m in ("cyjump", "uniform", "cyopt"):
                m_keys = sorted(data[(task, h, m)].keys())
                assert m_keys == ref_keys, f"Key mismatch for {task} h={h} {m}: {len(m_keys)} vs {len(ref_keys)}"
                for k in ref_keys:
                    u0_ref = _curve_of(data[(task, h, "cyjump")][k], "0")
                    u0_m = _curve_of(data[(task, h, m)][k], "0")
                    assert abs(u0_ref - u0_m) < 1e-4, f"u0 mismatch {task} h={h} {m} {k}: {u0_ref} vs {u0_m}"
                total_traj += len(m_keys)
            ex_keys = sorted(data[(task, h, "exact")].keys())
            assert set(ex_keys).issubset(set(ref_keys)), f"Exact keys outside ref for {task} h={h}"
            for k in ex_keys:
                u0_ref = _curve_of(data[(task, h, "cyjump")][k], "0")
                u0_ex = _curve_of(data[(task, h, "exact")][k], "0")
                assert abs(u0_ref - u0_ex) < 1e-4, f"u0 mismatch exact {task} h={h} {k}: {u0_ref} vs {u0_ex}"
            total_traj += len(ex_keys)
    print(f"[VERIFIED] All 13 task-scale cells aligned cleanly: {total_traj} trajectories (zero u0 mismatches).")
    return data


def summarize_group(data: dict, task: str, scales: tuple[int, ...]) -> dict:
    keys = []
    for h in scales:
        for (p, s) in sorted(data[(task, h, "cyjump")].keys()):
            keys.append((h, p, s))
    polys = sorted({(h, p) for h, p, _ in keys})

    # Per-polytope best-known solution within B<=500 across all available methods
    u_star_500: dict[tuple[int, int], float] = {}
    for h, p in polys:
        vals = []
        for s in (0, 1):
            for m in ("cyjump", "uniform", "cyopt", "exact"):
                if (p, s) in data[(task, h, m)]:
                    vals.append(_curve_of(data[(task, h, m)][(p, s)], "500"))
        u_star_500[(h, p)] = max(vals)

    out = {
        "task": task,
        "scales": list(scales),
        "n_polytopes": len(polys),
        "n_runs": len(keys),
        "checkpoints": {},
    }

    # Scoring overhead for single-model CYJump
    wall_sum = sum(float(data[(task, h, "cyjump")][(p, s)].get("wall_sec", 0.0)) for h, p, s in keys)
    score_sum = sum(float(data[(task, h, "cyjump")][(p, s)].get("score_sec", 0.0)) for h, p, s in keys)
    cyopt_wall_sum = sum(float(data[(task, h, "cyopt")][(p, s)].get("wall_sec", 0.0)) for h, p, s in keys)
    out["timing"] = {
        "cyjump_wall_mean": wall_sum / max(len(keys), 1),
        "cyjump_score_mean": score_sum / max(len(keys), 1),
        "cyjump_score_frac": score_sum / max(wall_sum, 1e-9),
        "cyopt_wall_mean": cyopt_wall_sum / max(len(keys), 1),
        "speedup_vs_cyopt": cyopt_wall_sum / max(wall_sum, 1e-9),
    }

    exact_keys = [(h, p, s) for (h, p, s) in keys if (p, s) in data[(task, h, "exact")]]
    exact_polys = sorted({(h, p) for h, p, _ in exact_keys})

    for ck in CHECKPOINTS:
        ck_out = {}
        for m in ("cyjump", "uniform", "cyopt"):
            raw_runs = [_curve_of(data[(task, h, m)][(p, s)], ck) for h, p, s in keys]
            u0_runs = [_curve_of(data[(task, h, m)][(p, s)], "0") for h, p, s in keys]
            clos_runs = [
                (r - u0) / max(u_star_500[(h, p)] - u0, 1e-9)
                for (h, p, _), r, u0 in zip(keys, raw_runs, u0_runs)
            ]
            entry = {
                "raw": _mean_se(raw_runs),
                "norm_closure_500": _mean_se(clos_runs),
                "gain_from_start": _mean_se([r - u0 for r, u0 in zip(raw_runs, u0_runs)]),
            }
            if task == "mori":
                entry["theo_gap_mori"] = _mean_se([(-r) - h for (h, _, _), r in zip(keys, raw_runs)])
            ck_out[m] = entry

        # Exact score over exact_keys (identical to keys on h<=50; 20 runs on WGC h=60)
        ex_raw = [_curve_of(data[(task, h, "exact")][(p, s)], ck) for h, p, s in exact_keys]
        ex_u0 = [_curve_of(data[(task, h, "exact")][(p, s)], "0") for h, p, s in exact_keys]
        ex_clos = [
            (r - u0) / max(u_star_500[(h, p)] - u0, 1e-9)
            for (h, p, _), r, u0 in zip(exact_keys, ex_raw, ex_u0)
        ]
        ck_out["exact"] = {
            "raw": _mean_se(ex_raw),
            "norm_closure_500": _mean_se(ex_clos),
            "cyjump_matched_raw": _mean_se([_curve_of(data[(task, h, "cyjump")][(p, s)], ck) for h, p, s in exact_keys]),
        }

        paired = {}
        for base in ("uniform", "cyopt"):
            dr = np.asarray([
                _curve_of(data[(task, h, "cyjump")][(p, s)], ck) - _curve_of(data[(task, h, base)][(p, s)], ck)
                for h, p, s in keys
            ])
            dp = np.asarray([
                float(np.mean([
                    _curve_of(data[(task, h, "cyjump")][(p, s)], ck) - _curve_of(data[(task, h, base)][(p, s)], ck)
                    for s in (0, 1)
                ]))
                for h, p in polys
            ])
            paired[f"cyjump_vs_{base}"] = {
                "run": _mean_se(dr),
                "poly": _mean_se(dp),
                "poly_wtl": [int(np.sum(dp > 1e-9)), int(np.sum(np.abs(dp) <= 1e-9)), int(np.sum(dp < -1e-9))],
                "run_wtl": [int(np.sum(dr > 1e-9)), int(np.sum(np.abs(dr) <= 1e-9)), int(np.sum(dr < -1e-9))],
            }

        dr_ex = np.asarray([
            _curve_of(data[(task, h, "cyjump")][(p, s)], ck) - _curve_of(data[(task, h, "exact")][(p, s)], ck)
            for h, p, s in exact_keys
        ])
        dp_ex = np.asarray([
            float(np.mean([
                _curve_of(data[(task, h, "cyjump")][(p, s)], ck) - _curve_of(data[(task, h, "exact")][(p, s)], ck)
                for s in (0, 1)
            ]))
            for h, p in exact_polys
        ])
        paired["cyjump_vs_exact"] = {
            "run": _mean_se(dr_ex),
            "poly": _mean_se(dp_ex),
            "poly_wtl": [int(np.sum(dp_ex > 1e-9)), int(np.sum(np.abs(dp_ex) <= 1e-9)), int(np.sum(dp_ex < -1e-9))],
            "run_wtl": [int(np.sum(dr_ex > 1e-9)), int(np.sum(np.abs(dr_ex) <= 1e-9)), int(np.sum(dr_ex < -1e-9))],
            "n_runs": len(exact_keys),
            "n_polytopes": len(exact_polys),
        }
        ck_out["paired"] = paired
        out["checkpoints"][ck] = ck_out
    return out


def _set_diag_rc() -> None:
    plt.rcParams.update({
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
    })


def _diag_panels(titles: list[str]):
    fig, axes = plt.subplots(1, 3, figsize=(6.48, 1.76))
    fig.subplots_adjust(left=0.064, right=0.987, top=0.806, bottom=0.222, wspace=0.37)
    for col, (title, ax) in enumerate(zip(titles, axes)):
        fig.text(
            (col + 0.5) / 3, 0.955, f"({chr(97 + col)}) {title}",
            fontsize=8.25, color=INK, weight="bold", ha="center", va="top",
        )
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    return fig, axes


def build_fig3_ranking_single() -> None:
    """Figure 3: Single-model MSE calibration shift + zero-shot h=50 NDCG & Hit@25% (mean +- SE)."""
    _set_diag_rc()
    cal = json.loads((ART_DIR / "raw_mse_calibration_s0.json").read_text())
    off = json.loads((ART_DIR / "h50_loss_ablation_s0.json").read_text())

    fig, (a, b, c) = _diag_panels(["Calibration by scale", "Pool NDCG@$k$ at $h=50$", "Best child retained"])

    a.plot([6, 32], [6, 32], color=INK, lw=0.9, ls="--")
    for keys, color, label in [(["h20", "h25", "h30"], SLATE, "$h=20,25,30$"), (["h50"], RUST, "$h=50$")]:
        x = np.concatenate([cal[k]["yt_sample"] for k in keys])
        y = np.concatenate([cal[k]["yp_sample"] for k in keys])
        a.scatter(x, y, c=color, s=2.2, alpha=0.45, edgecolors="none", label=label, rasterized=False)
    a.set(
        xlim=(6, 32), ylim=(6, 32), xticks=[10, 20, 30], yticks=[10, 20, 30],
        xlabel="Measured log volume", ylabel="Predicted log volume",
    )
    a.legend(loc="upper left", markerscale=3, handlelength=0.8, handletextpad=0.3, borderaxespad=0, labelspacing=0.2)

    methods = [
        ("Random", "random", SLATE),
        ("Direct MSE", "raw_mse", INK),
        ("Group MSE", "std_mse", RUST),
        ("Pairwise", "pairwise_gap", TEAL),
    ]

    b.grid(False)
    b.spines["left"].set_visible(False)
    for idx, (label, key, color) in enumerate(methods):
        y = 3 - idx
        m = off[key]["ndcg_pool"]["mean"]
        se = off[key]["ndcg_poly"]["stderr"]
        b.hlines(y, m - se, m + se, color=color, lw=1.7)
        b.scatter(m, y, color=color, s=20, zorder=3)
        b.text(-0.02, y, label, fontsize=6.7, va="center", ha="right", color=color)
        b.text(0.75, y, f"{m:.3f}", fontsize=6.7, va="center", ha="right", color=color)
    b.set(yticks=[], ylim=(-0.55, 3.55), xlim=(-0.03, 0.76), xticks=[0.0, 0.2, 0.4, 0.6], xlabel="NDCG$@k$ ($\\pm$ SE)")

    c.grid(False)
    c.spines["left"].set_visible(False)
    for idx, (label, key, color) in enumerate(methods):
        y = 3 - idx
        m = off[key]["hit25_pool"]["mean"]
        se = off[key]["hit25_poly"]["stderr"]
        c.hlines(y, m - se, m + se, color=color, lw=1.7)
        c.scatter(m, y, color=color, s=20, zorder=3)
        c.text(-0.02, y, label, fontsize=6.7, va="center", ha="right", color=color)
        c.text(0.92, y, f"{100 * m:.1f}%", fontsize=6.7, va="center", ha="right", color=color)
    c.set(yticks=[], ylim=(-0.55, 3.55), xlim=(-0.03, 0.93), xticks=[0.0, 0.25, 0.50, 0.75], xlabel="Hit@25% ($\\pm$ SE)")
    c.xaxis.set_major_formatter(PercentFormatter(1))

    fig.subplots_adjust(left=0.064, right=0.988, top=0.806, bottom=0.222, wspace=0.52)
    out_p = FIG_DIR / "design_ranking_single.pdf"
    fig.savefig(out_p, metadata={"CreationDate": None})
    fig.savefig(PAPER_IMG / "design_ranking_single.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def build_fig4_quota_pool_single() -> dict:
    """Figure 4: Single-model volume score ranking on h=35 p=0 s=0 first pool (Top 16 vs Face Quota)."""
    with zipfile.ZipFile(REPO / "eval/sweep/icml_revision_20261220/results/supplement/cyjump.zip") as zf:
        pool = json.loads(zf.read("cyjump/pool.json"))
    qp = json.loads((ART_DIR / "quota_pool_h35_p0_s0.json").read_text())
    scores = qp["scores"]
    selected = [tuple(x) for x in qp["selected_dnas"]]

    # Cross-check against live closed-loop query trace if available
    qtrace = SM_ROOT / "volume_h35_v3_s0/queries/v3_s0/p0_s0.jsonl"
    if qtrace.exists():
        with qtrace.open() as f:
            next(f)
            trace_sel = [tuple(json.loads(next(f))["dna"]) for _ in range(16)]
        assert trace_sel == selected, "Single-model quota pool mismatch vs live rollout trace!"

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
    top_face_id = max(set(top16_faces), key=lambda f: top16_faces.count(f))
    top_face_cnt = top16_faces.count(top_face_id)
    assert len(points) == 94 and len(labels) == 12
    assert [p["chosen"] for p in sorted(points, key=lambda p: (p["tier"], p["rank"]))[:16]] == list(range(1, 17))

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
    fig.savefig(FIG_DIR / "quota_pool_single.pdf", bbox_inches="tight", pad_inches=.04)
    fig.savefig(PAPER_IMG / "quota_pool_single.pdf", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)
    return {
        "n_feasible": len(points),
        "n_faces": len(labels),
        "top16_unique": n_top16_unique,
        "top_face_id": int(top_face_id),
        "top_face_cnt": int(top_face_cnt),
    }


def plot_search_curves_single(summary: dict) -> None:
    """Plot B=500 single-model search curves: (1) Volume & Axion (2x3), (2) Mori (1x3) & WGC (1x4 incl. h=60)."""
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
        "font.family": "DejaVu Sans", "font.size": 9.4,
        "axes.labelcolor": ink, "text.color": ink, "axes.titlecolor": ink,
        "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
        "axes.formatter.useoffset": False,
    })
    qs = [int(c) for c in CHECKPOINTS]
    x = np.sqrt(qs)

    def _draw_ax(ax, task: str, h: int, title_letter: str, include_exact: bool = True, show_ylabel: bool = False):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=8.2)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8EF", lw=.8)
        ax.set_xticks(x, [str(q) for q in qs])
        ax.set_xlim(-0.04 * x[-1], 1.04 * x[-1])
        blk = summary[task][f"h{h}"]
        n_p = blk["n_polytopes"]
        extra = f" ({n_p}p)" if (task == "wgc" and h >= 50) else ""
        ax.set_title(f"({title_letter})  $h={h}${extra}", loc="left", fontweight="bold", fontsize=10.0)
        order = ("exact", "cyopt", "uniform", "cyjump") if include_exact else ("cyopt", "uniform", "cyjump")
        for m in order:
            means = np.array([blk["checkpoints"][c][m]["raw"]["mean"] for c in CHECKPOINTS])
            ses = np.array([blk["checkpoints"][c][m]["raw"]["stderr"] for c in CHECKPOINTS])
            lw = 2.1 if m == "cyjump" else 1.5
            z = 5 if m == "cyjump" else 3
            ax.fill_between(x, means - ses, means + ses, color=colors[m], alpha=0.14 if m == "cyjump" else 0.08, lw=0)
            ax.plot(
                x, means, color=colors[m], marker=markers[m], lw=lw, markersize=4.3,
                markeredgecolor="white", markeredgewidth=.5, label=names[m], zorder=z,
            )
        if show_ylabel:
            ax.set_ylabel(ylabels[task])

    handles = [
        Line2D([], [], color=colors[m], marker=markers[m], lw=2.0 if m == "cyjump" else 1.5,
               ms=5.0, markeredgecolor="white", markeredgewidth=.5, label=names[m])
        for m in ("cyjump", "uniform", "cyopt", "exact")
    ]

    # Figure 5: Volume & Axion (2 x 3)
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 5.85), squeeze=False)
    fig.subplots_adjust(left=.095, right=.985, top=.91, bottom=.095, wspace=.28, hspace=.36)
    for i, task in enumerate(("volume", "axion")):
        for j, h in enumerate((30, 35, 50)):
            _draw_ax(axes[i, j], task, h, chr(97 + 3 * i + j), include_exact=True, show_ylabel=(j == 0))
    fig.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 1.005))
    fig.supxlabel("Objective queries (square-root scale; shaded bands show $\\pm$1 cross-run standard error)",
                  fontsize=9.5, x=.535, y=.015)
    fig.savefig(FIG_DIR / "search_curves_vol_axion.pdf", bbox_inches="tight", pad_inches=.045)
    fig.savefig(PAPER_IMG / "search_curves_vol_axion.pdf", bbox_inches="tight", pad_inches=.045)
    plt.close(fig)

    # Figure 6: Mori (3 panels top) + Axion WGC (4 panels bottom: h=30, 35, 50, 60)
    fig = plt.figure(figsize=(10.2, 5.95))
    gs_top = GridSpec(1, 3, figure=fig, left=.085, right=.988, top=.91, bottom=.56, wspace=.27)
    gs_bot = GridSpec(1, 4, figure=fig, left=.085, right=.988, top=.44, bottom=.095, wspace=.35)
    for j, h in enumerate((30, 35, 50)):
        ax = fig.add_subplot(gs_top[0, j])
        _draw_ax(ax, "mori", h, chr(97 + j), include_exact=True, show_ylabel=(j == 0))
    for j, h in enumerate((30, 35, 50, 60)):
        ax = fig.add_subplot(gs_bot[0, j])
        _draw_ax(ax, "wgc", h, chr(100 + j), include_exact=(h <= 50), show_ylabel=(j == 0))
    fig.legend(handles=handles, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.535, 1.005))
    fig.supxlabel("Objective queries (square-root scale; shaded bands show $\\pm$1 cross-run standard error)",
                  fontsize=9.5, x=.535, y=.015)
    fig.savefig(FIG_DIR / "search_curves_mori_wgc.pdf", bbox_inches="tight", pad_inches=.045)
    fig.savefig(PAPER_IMG / "search_curves_mori_wgc.pdf", bbox_inches="tight", pad_inches=.045)
    plt.close(fig)


def _fmt_pm(mean: float, se: float, dec: int = 3, signed: bool = False, bold: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{dec}f}}"
    body = f"{fmt.format(mean)} \\pm {se:.{dec}f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def _fmt_pct_pm(mean: float, se: float, bold: bool = False) -> str:
    body = f"{100 * mean:.1f} \\pm {100 * se:.1f}\\%"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def _write_rows(path: Path, rows: list[str]) -> None:
    if rows and rows[-1].endswith(r" \\"):
        rows = rows[:-1] + [rows[-1][:-3]]
    path.write_text("\n".join(rows), encoding="utf-8")


def write_latex_tables(summary: dict, all_runs: dict) -> None:
    off = json.loads((ART_DIR / "h50_loss_ablation_s0.json").read_text())

    # 1. Table 1 (sm_main_rows.tex): all 13 task x scale rows (including WGC h=50 30p and h=60 30p)
    rows_main = []
    for ti, task in enumerate(TASKS):
        if ti > 0:
            rows_main.append(r"\midrule")
        for si, h in enumerate(TASK_SCALES[task]):
            blk = summary[task][f"h{h}"]
            n_runs = blk["n_runs"]
            t_col = TASK_LABELS[task] if si == 0 else ""
            cells = []
            for ck in ("100", "500"):
                c = blk["checkpoints"][ck]
                vals = {m: c[m]["raw"]["mean"] for m in ("cyopt", "uniform", "cyjump")}
                best_m = max(vals, key=vals.get)
                for m in ("cyopt", "uniform", "cyjump"):
                    cells.append(_fmt_pm(c[m]["raw"]["mean"], c[m]["raw"]["stderr"], dec=3, bold=(m == best_m)))
            rows_main.append(f"{t_col} & {h} & {n_runs} & " + " & ".join(cells) + r" \\")
    _write_rows(PAPER_SUP / "sm_main_rows.tex", rows_main)

    # 2. Table 2 (sm_pooled_rows.tex): Pooled OOD extrapolation across all 4 tasks (+ WGC h=50,60 large-scale)
    pooled_specs = [
        ("volume", "pooled_ood", "Volume", "35, 50"),
        ("axion", "pooled_ood", "Axion", "35, 50"),
        ("mori", "pooled_ood", "Mori", "30, 35, 50"),
        ("wgc", "pooled_ood", "Axion WGC", "35, 50, 60"),
        ("wgc", "pooled_large", "Axion WGC (large)", "50, 60"),
    ]
    rows_pooled = []
    for ti, (task, grp_key, label, sc_str) in enumerate(pooled_specs):
        if ti > 0:
            rows_pooled.append(r"\midrule")
        blk = summary[task][grp_key]
        for qi, ck in enumerate(("100", "500")):
            c = blk["checkpoints"][ck]
            t_col = f"{label} ({blk['n_runs']})" if qi == 0 else ""
            sc_col = sc_str if qi == 0 else ""
            gu = c["paired"]["cyjump_vs_uniform"]["run"]
            gc = c["paired"]["cyjump_vs_cyopt"]["run"]
            clos_j = c["cyjump"]["norm_closure_500"]
            clos_u = c["uniform"]["norm_closure_500"]
            clos_c = c["cyopt"]["norm_closure_500"]
            best_c = max(clos_j["mean"], clos_u["mean"], clos_c["mean"])
            def _b(x):
                return _fmt_pct_pm(x["mean"], x["stderr"], bold=(abs(x["mean"] - best_c) < 1e-9))
            rows_pooled.append(
                f"{t_col} & {sc_col} & {ck} & {_fmt_pm(gu['mean'], gu['stderr'], 3, True)} & "
                f"{_fmt_pm(gc['mean'], gc['stderr'], 3, True)} & "
                f"{_b(clos_j)} & {_b(clos_u)} & {_b(clos_c)} \\\\"
            )
    _write_rows(PAPER_SUP / "sm_pooled_rows.tex", rows_pooled)

    # 3. Table 3 (sm_exact_rows.tex): Pooled OOD CYJump vs Exact Score across all 4 tasks
    rows_exact = []
    for ti, task in enumerate(TASKS):
        if ti > 0:
            rows_exact.append(r"\midrule")
        blk = summary[task]["pooled_ood"]
        for qi, ck in enumerate(("100", "500")):
            c = blk["checkpoints"][ck]
            ex = c["exact"]["raw"]
            cj = c["exact"]["cyjump_matched_raw"]
            g = c["paired"]["cyjump_vs_exact"]["run"]
            wtl = c["paired"]["cyjump_vs_exact"]["poly_wtl"]
            n_ex = c["paired"]["cyjump_vs_exact"]["n_runs"]
            t_col = f"{TASK_LABELS[task]} ({n_ex})" if qi == 0 else ""
            rows_exact.append(
                f"{t_col} & {ck} & {_fmt_pm(ex['mean'], ex['stderr'])} & "
                f"{_fmt_pm(cj['mean'], cj['stderr'], bold=True)} & "
                f"{_fmt_pm(g['mean'], g['stderr'], 3, True)} & {wtl[0]}/{wtl[1]}/{wtl[2]} \\\\"
            )
    _write_rows(PAPER_SUP / "sm_exact_rows.tex", rows_exact)

    # 4. Appendix Table (sm_exact_scale_rows.tex): All 13 task x scale cells CYJump - Exact Score
    rows_ex_sc = []
    for ti, task in enumerate(TASKS):
        if ti > 0:
            rows_ex_sc.append(r"\midrule")
        for si, h in enumerate(TASK_SCALES[task]):
            blk = summary[task][f"h{h}"]
            t_col = TASK_LABELS[task] if si == 0 else ""
            g100 = blk["checkpoints"]["100"]["paired"]["cyjump_vs_exact"]["run"]
            g500 = blk["checkpoints"]["500"]["paired"]["cyjump_vs_exact"]["run"]
            w500 = blk["checkpoints"]["500"]["paired"]["cyjump_vs_exact"]["poly_wtl"]
            n_ex = blk["checkpoints"]["500"]["paired"]["cyjump_vs_exact"]["n_runs"]
            rows_ex_sc.append(
                f"{t_col} & {h} & {n_ex} & "
                f"{_fmt_pm(g100['mean'], g100['stderr'], 3, True)} & "
                f"{_fmt_pm(g500['mean'], g500['stderr'], 3, True)} & "
                f"{w500[0]}/{w500[1]}/{w500[2]} \\\\"
            )
    _write_rows(PAPER_SUP / "sm_exact_scale_rows.tex", rows_ex_sc)

    # 5. Appendix Table (sm_offline_rows.tex): Single-model h=50 offline ranking loss ablation
    rows_off = []
    for label, key, bold in [
        ("Random", "random", False),
        ("Direct MSE", "raw_mse", False),
        ("Group-standardized MSE", "std_mse", False),
        ("Pairwise ranking (gap-weighted)", "pairwise_gap", True),
    ]:
        r = off[key]
        s_rho = _fmt_pm(r["spearman"]["mean"], r["spearman"]["stderr"], 3)
        s_ndcg = _fmt_pm(r["ndcg_pool"]["mean"], r["ndcg_poly"]["stderr"], 3, bold=bold)
        s_hit = _fmt_pct_pm(r["hit25_pool"]["mean"], r["hit25_poly"]["stderr"], bold=bold)
        if bold:
            rows_off.append(f"\\textbf{{{label}}} & {s_rho} & {s_ndcg} & {s_hit} \\\\")
        else:
            rows_off.append(f"{label} & {s_rho} & {s_ndcg} & {s_hit} \\\\")
    _write_rows(PAPER_SUP / "sm_offline_rows.tex", rows_off)

    # 6. Appendix Table (sm_instance_rows.tex): Per-polytope paired gains across the shared 45-polytope benchmark
    inst_meta = {}
    with (PAPER_SUP / "instances.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inst_meta[(int(r["h"]), int(r["polytope_index"]))] = (
                int(r["vertices"]), int(r["mutable_faces"]), int(r["sampled_faces"])
            )
    rows_inst = []
    for h in (30, 35, 50):
        polys = sorted({p for p, _ in all_runs[("volume", h, "cyjump")]})
        for p in polys:
            v_cnt, l_cnt, s_cnt = inst_meta[(h, p)]
            cols = [str(h), str(p), str(v_cnt), str(l_cnt), str(s_cnt)]
            for task in TASKS:
                if (p, 0) not in all_runs[(task, h, "cyjump")]:
                    cols.extend(["---", "---"])
                else:
                    for ck in ("100", "500"):
                        d = np.mean([
                            _curve_of(all_runs[(task, h, "cyjump")][(p, s)], ck)
                            - _curve_of(all_runs[(task, h, "uniform")][(p, s)], ck)
                            for s in (0, 1)
                        ])
                        cols.append(f"${d:+.3f}$")
            rows_inst.append(" & ".join(cols) + r" \\")
    _write_rows(PAPER_SUP / "sm_instance_rows.tex", rows_inst)


def main() -> None:
    all_runs = load_all_single_model_runs()
    summary = {}
    for task in TASKS:
        t_out = {}
        for h in TASK_SCALES[task]:
            t_out[f"h{h}"] = summarize_group(all_runs, task, (h,))
        t_out["pooled_ood"] = summarize_group(all_runs, task, POOLED_SCALES[task])
        if task == "wgc":
            t_out["pooled_large"] = summarize_group(all_runs, task, (50, 60))
        summary[task] = t_out

    build_fig3_ranking_single()
    pool_info = build_fig4_quota_pool_single()
    plot_search_curves_single(summary)
    write_latex_tables(summary, all_runs)
    summary["quota_pool_single"] = pool_info
    (ART_DIR / "master_summary_single_b500.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SAVED]", ART_DIR / "master_summary_single_b500.json")
    print("[QUOTA POOL SINGLE]", pool_info)

    print("\n=== MASTER SINGLE-MODEL B=500 SUMMARY ===")
    for task in TASKS:
        print(f"\n--- {task.upper()} ---")
        labels = [f"h{h}" for h in TASK_SCALES[task]] + ["pooled_ood"] + (["pooled_large"] if task == "wgc" else [])
        for lbl in labels:
            blk = summary[task][lbl]
            c500 = blk["checkpoints"]["500"]
            tm = blk["timing"]
            parts = []
            for m in ("cyjump", "uniform", "cyopt"):
                rm, rs = c500[m]["raw"]["mean"], c500[m]["raw"]["stderr"]
                cm = 100 * c500[m]["norm_closure_500"]["mean"]
                parts.append(f"{m}={rm:7.3f}±{rs:.3f} ({cm:4.1f}%)")
            gu = c500["paired"]["cyjump_vs_uniform"]
            gc = c500["paired"]["cyjump_vs_cyopt"]
            print(
                f"  {lbl:12s} (N={blk['n_runs']:3d}, sc={100*tm['cyjump_score_frac']:4.1f}%): "
                + " | ".join(parts)
                + f" | vsU:{gu['run']['mean']:+.3f}({gu['poly_wtl'][0]}/{gu['poly_wtl'][2]})"
                + f" vsC:{gc['run']['mean']:+.3f}({gc['poly_wtl'][0]}/{gc['poly_wtl'][2]})"
            )


if __name__ == "__main__":
    main()
