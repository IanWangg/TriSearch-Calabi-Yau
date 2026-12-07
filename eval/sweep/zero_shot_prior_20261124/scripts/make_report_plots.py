"""Generate publication-grade plots for the Zero-Shot Prior study."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/eval/sweep/zero_shot_prior_20261124")
PLOTS_DIR = STUDY_DIR / "plots"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def plot_phase1_ablation() -> Path:
    p1 = json.loads((STUDY_DIR / "results" / "phase1" / "phase1_summary.json").read_text(encoding="utf-8"))
    b_gb = p1["baselines_gb"]
    vars_d = p1["variants"]

    label_map = {
        "heur_smaller_symdiff": "Heur: Smaller Symdiff",
        "random": "Random",
        "old_move_scorer_rank": "Old Move Scorer (Rank)",
        "old_move_scorer_rank+feas": "Old Move Scorer (Rank+Feas)",
        "v1_pairwise_dv": "V1 Pairwise dlnV",
        "v2_circuits_only": "V2 Circuits Only",
        "v2_circuits_pd": "V2 Circuits + PD (Selected)",
        "v2_full": "V2 Full (Circuits+PD+TriDual)",
        "v2_full_listnet": "V2 Full (ListNet)",
        "v2_full_mse": "V2 Full (MSE)",
    }

    order_bt = [
        "heur_smaller_symdiff",
        "random",
        "old_move_scorer_rank",
        "old_move_scorer_rank+feas",
        "v1_pairwise_dv",
        "v2_circuits_only",
        "v2_full",
        "v2_full_listnet",
        "v2_full_mse",
        "v2_circuits_pd",
    ]
    order_gb = [
        "random",
        "v2_full_mse",
        "v2_circuits_only",
        "v2_full_listnet",
        "v2_full",
        "v1_pairwise_dv",
        "v2_circuits_pd",
    ]

    def _get_entry(k: str) -> dict:
        return b_gb[k] if k in b_gb else vars_d[k]["gb"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)

    # Panel 1: Global 128->16 Gain
    ax = axes[0]
    y = np.arange(len(order_gb))
    means = [_get_entry(k)["global_128_to_16_gain"]["mean"] for k in order_gb]
    lo = [means[i] - _get_entry(k)["global_128_to_16_gain"]["ci_low"] for i, k in enumerate(order_gb)]
    hi = [_get_entry(k)["global_128_to_16_gain"]["ci_high"] - means[i] for i, k in enumerate(order_gb)]
    colors = ["#2563eb" if k == "v2_circuits_pd" else ("#94a3b8" if k == "random" else "#64748b") for k in order_gb]
    ax.barh(y, means, xerr=[lo, hi], color=colors, height=0.62, capsize=3, alpha=0.92, ecolor="#334155")
    ax.axvline(0.0, color="#475569", lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order_gb])
    ax.set_xlabel("Global 128 -> 16 Gain (ln V)")
    ax.set_title("(a) Global Candidate Selection (128 -> 16)")
    ax.set_xlim(-0.70, 1.95)
    ax.grid(axis="x", alpha=0.25)
    for yi, m in enumerate(means):
        ax.text(m + hi[yi] + 0.04, yi, f"{m:+.3f}", va="center", ha="left", fontsize=8.5,
                fontweight="bold" if order_gb[yi] == "v2_circuits_pd" else "normal")

    # Panel 2: Global Spearman
    ax = axes[1]
    order_rho = sorted(order_gb, key=lambda k: _get_entry(k)["global_spearman"]["mean"])
    y = np.arange(len(order_rho))
    means = [_get_entry(k)["global_spearman"]["mean"] for k in order_rho]
    lo = [means[i] - _get_entry(k)["global_spearman"]["ci_low"] for i, k in enumerate(order_rho)]
    hi = [_get_entry(k)["global_spearman"]["ci_high"] - means[i] for i, k in enumerate(order_rho)]
    colors = ["#2563eb" if k == "v2_circuits_pd" else ("#94a3b8" if k == "random" else "#64748b") for k in order_rho]
    ax.barh(y, means, xerr=[lo, hi], color=colors, height=0.62, capsize=3, alpha=0.92, ecolor="#334155")
    ax.axvline(0.0, color="#475569", lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order_rho])
    ax.set_xlabel("Global Pool Spearman rho")
    ax.set_title("(b) Global Spearman Correlation")
    ax.set_xlim(-0.04, 0.62)
    ax.grid(axis="x", alpha=0.25)
    for yi, m in enumerate(means):
        ax.text(m + hi[yi] + 0.012, yi, f"{m:+.3f}", va="center", ha="left", fontsize=8.5,
                fontweight="bold" if order_rho[yi] == "v2_circuits_pd" else "normal")

    # Panel 3: Breakthrough Hit@25%
    ax = axes[2]
    y = np.arange(len(order_bt))
    means = [_get_entry(k)["bt05_hit_at_25pct"]["mean"] for k in order_bt]
    lo = [means[i] - _get_entry(k)["bt05_hit_at_25pct"]["ci_low"] for i, k in enumerate(order_bt)]
    hi = [_get_entry(k)["bt05_hit_at_25pct"]["ci_high"] - means[i] for i, k in enumerate(order_bt)]
    colors = [
        "#2563eb" if k == "v2_circuits_pd"
        else ("#f59e0b" if k.startswith("old_move") else ("#94a3b8" if k in ("random", "heur_smaller_symdiff") else "#64748b"))
        for k in order_bt
    ]
    ax.barh(y, means, xerr=[lo, hi], color=colors, height=0.62, capsize=3, alpha=0.92, ecolor="#334155")
    ax.axvline(0.25, color="#475569", lw=1.0, ls=":", label="Uniform 25%")
    ax.set_yticks(y)
    ax.set_yticklabels([label_map[k] for k in order_bt])
    ax.set_xlabel("Breakthrough (dlnV > 0.5) Hit@25%")
    ax.set_title("(c) Breakthrough Detection Hit@25%")
    ax.set_xlim(0.0, 0.76)
    ax.grid(axis="x", alpha=0.25)
    for yi, m in enumerate(means):
        ax.text(m + hi[yi] + 0.012, yi, f"{m:.3f}", va="center", ha="left", fontsize=8.5,
                fontweight="bold" if order_bt[yi] == "v2_circuits_pd" else "normal")

    fig.suptitle("Phase 1 Disjoint-Polytope 5-Fold Offline CV (h11 = 50, poly0..9, 95% Cluster-Bootstrap CI)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = PLOTS_DIR / "phase1_ablation_h11_50.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


STYLE_MAP = {
    "surrogate_befs_r2_ens3": ("R2 Surrogate Ens3 (Ours)", "#1d4ed8", "-", 2.6, "o"),
    "r2_dpp_map": ("R2 Surrogate Ens3 + DPP-MAP", "#0f766e", "-", 2.6, "D"),
    "surrogate_befs_r1_ens3": ("R1 Surrogate Ens3", "#0284c7", "--", 2.1, "s"),
    "surrogate_befs_r1_single": ("R1 Surrogate Single (V2)", "#0ea5e9", "-.", 1.7, "^"),
    "surrogate_befs_r1_v1": ("R1 Surrogate Single (V1)", "#7c3aed", ":", 1.7, "d"),
    "face_mutation_befs_randomK": ("Face Mutation BeFS (RandomK)", "#ea580c", "--", 1.8, "v"),
    "face_mutation_befs": ("Face Mutation BeFS", "#dc2626", "-", 2.0, "P"),
    "cyopt_ga_cached": ("Cyopt GA (Cached)", "#16a34a", "-.", 1.9, "X"),
    "cyopt_ga": ("Cyopt GA (Uncached)", "#65a30d", ":", 1.6, "*"),
    "best_first": ("Flip Best-First", "#64748b", ":", 1.6, "."),
}


def _plot_anytime_curves(summary_path: Path, out_path: Path, title: str, inset_xlim: tuple[int, int], inset_ylim: tuple[float, float]) -> Path:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    methods = s["methods"]
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)

    order = [
        "surrogate_befs_r2_ens3",
        "r2_dpp_map",
        "surrogate_befs_r1_ens3",
        "surrogate_befs_r1_single",
        "surrogate_befs_r1_v1",
        "face_mutation_befs_randomK",
        "face_mutation_befs",
        "cyopt_ga_cached",
        "cyopt_ga",
        "best_first",
    ]
    ci_shaded = {"surrogate_befs_r2_ens3", "r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached"}

    axins = ax.inset_axes([0.46, 0.08, 0.51, 0.43])
    for name in order:
        if name not in methods:
            continue
        label, col, ls, lw, mk = STYLE_MAP[name]
        curve = methods[name]["curve"]
        xs = sorted(int(k) for k in curve.keys())
        ys = [curve[str(x)]["mean"] for x in xs]
        lo = [curve[str(x)]["ci_low"] for x in xs]
        hi = [curve[str(x)]["ci_high"] for x in xs]
        z = 5 if "r2" in name else (4 if "r1" in name else 3)
        ax.plot(xs, ys, label=f"{label} ({ys[-1]:.2f})", color=col, ls=ls, lw=lw, marker=mk, ms=4.5, zorder=z)
        if name in ci_shaded:
            ax.fill_between(xs, lo, hi, color=col, alpha=0.10, zorder=z - 1)
        axins.plot(xs, ys, color=col, ls=ls, lw=lw * 0.9, marker=mk, ms=3.8, zorder=z)

    ax.set_xlabel("Unique Objective Evaluations (Budget)")
    ax.set_ylabel("Mean Best ln(V_CY)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlim(-20, s["budget"] + 25)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=True, framealpha=0.95, ncol=3)

    axins.set_xlim(*inset_xlim)
    axins.set_ylim(*inset_ylim)
    axins.grid(True, alpha=0.25)
    axins.set_title("Zoom: Budget 250 -> 1000", fontsize=9)
    ax.indicate_inset_zoom(axins, edgecolor="#475569", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_h35_paired_and_symdiff() -> Path:
    s = json.loads((STUDY_DIR / "results" / "phase3_h35" / "summary.json").read_text(encoding="utf-8"))
    raw = [json.loads(l) for l in (STUDY_DIR / "results" / "phase3_h35" / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_algo = {}
    for r in raw:
        by_algo.setdefault(r["algorithm"], {})[(r["polytope_index"], r["start_index"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    # Panel (a): Paired deltas vs baselines on h11=35
    pairs = [
        ("R2 Ens3 vs Cyopt GA", "surrogate_befs_r2_ens3", "cyopt_ga", "#16a34a"),
        ("R2 Ens3 vs Cyopt GA (Cached)", "surrogate_befs_r2_ens3", "cyopt_ga_cached", "#0d9488"),
        ("R2 Ens3 vs Flip Best-First", "surrogate_befs_r2_ens3", "best_first", "#64748b"),
        ("R2 Ens3 vs Face Mut. BeFS", "surrogate_befs_r2_ens3", "face_mutation_befs", "#1d4ed8"),
        ("R1 Ens3 vs Face Mut. BeFS", "surrogate_befs_r1_ens3", "face_mutation_befs", "#0284c7"),
        ("R2 Ens3 vs RandomK BeFS", "surrogate_befs_r2_ens3", "face_mutation_befs_randomK", "#ea580c"),
    ]
    rng = np.random.default_rng(7)
    y_pos = np.arange(len(pairs))
    ax1.axvline(0.0, color="#dc2626", ls="--", lw=1.2)
    for idx, (lbl, a_name, b_name, col) in enumerate(pairs):
        common = sorted(set(by_algo[a_name].keys()) & set(by_algo[b_name].keys()))
        diffs = np.array([by_algo[a_name][k]["best_lnV"] - by_algo[b_name][k]["best_lnV"] for k in common])
        stat = s["methods"][a_name]["vs"][b_name]
        w, t, l = stat["start_wtl"]
        jitter = rng.uniform(-0.18, 0.18, size=len(diffs))
        ax1.scatter(diffs, np.full_like(diffs, idx) + jitter, color=col, alpha=0.45, s=22, edgecolors="none")
        ax1.errorbar(
            stat["mean"], idx,
            xerr=[[stat["mean"] - stat["ci_low"]], [stat["ci_high"] - stat["mean"]]],
            fmt="o", color="#0f172a", ecolor="#0f172a", elinewidth=2.0, capsize=4, ms=6, zorder=5,
        )
        ax1.text(max(stat["ci_high"], diffs.max()) + 0.18, idx,
                 f"{stat['mean']:+.3f} (W/L={w}/{l})", va="center", ha="left", fontsize=8.8)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[0] for p in pairs])
    ax1.set_xlabel("Paired Start Gain Delta ln(V_CY) (40 Paired Starts)")
    ax1.set_title("(a) Paired Per-Start Improvement on Unseen h11=35")
    ax1.set_xlim(-3.4, 8.2)
    ax1.grid(axis="x", alpha=0.25)

    # Panel (b): Wall time & GPU scoring time + Symdiff P90 annotations
    methods_b = [
        "surrogate_befs_r2_ens3",
        "surrogate_befs_r1_ens3",
        "surrogate_befs_r1_single",
        "surrogate_befs_r1_v1",
        "face_mutation_befs_randomK",
        "face_mutation_befs",
        "cyopt_ga_cached",
        "best_first",
        "cyopt_ga",
    ]
    yb = np.arange(len(methods_b))
    walls = np.array([s["methods"][m]["mean_wall_sec"] for m in methods_b])
    scores = np.array([s["methods"][m]["mean_score_sec"] for m in methods_b])
    search_only = walls - scores
    cols_b = [STYLE_MAP[m][1] for m in methods_b]
    ax2.barh(yb, search_only, color=cols_b, height=0.60, alpha=0.88, label="CYTools/Mosek Search Time")
    ax2.barh(yb, scores, left=search_only, color="#0f172a", height=0.60, label="GPU Surrogate Scoring Time")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([STYLE_MAP[m][0] for m in methods_b])
    ax2.set_xlabel("Mean Rollout Wall Time per Start (seconds)")
    ax2.set_title("(b) Search + GPU Scoring Time & Jump Symdiff P90 (h11=35)")
    ax2.set_xlim(0, 2650)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)
    for i, m in enumerate(methods_b):
        sd90 = s["methods"][m]["symdiff_p90"]
        sd_txt = f"  | sd90={sd90:.1f}" if sd90 is not None else ""
        sc_txt = f" (gpu={scores[i]:.1f}s)" if scores[i] > 0 else ""
        ax2.text(walls[i] + 25, i, f"{walls[i]:.0f}s{sc_txt}{sd_txt}", va="center", ha="left", fontsize=8.3)

    fig.suptitle("OOD Evaluation on h11=35 (20 Polytopes x 2 Starts = 40 Starts, Budget = 1000)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = PLOTS_DIR / "h11_35_paired_and_symdiff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    outs = [
        plot_phase1_ablation(),
        _plot_anytime_curves(
            STUDY_DIR / "results" / "phase3_h35" / "summary.json",
            PLOTS_DIR / "h11_35_anytime_curves.png",
            "Zero-Shot Out-of-Distribution Optimization on Unseen h11=35 (40 Paired Starts)",
            inset_xlim=(240, 1020),
            inset_ylim=(19.0, 24.1),
        ),
        plot_h35_paired_and_symdiff(),
        _plot_anytime_curves(
            STUDY_DIR / "results" / "phase3_h30" / "summary.json",
            PLOTS_DIR / "h11_30_test_anytime_curves.png",
            "In-Scale Held-Out Test Optimization on h11=30 (30 Paired Starts)",
            inset_xlim=(240, 1020),
            inset_ylim=(16.2, 20.55),
        ),
    ]
    h50_summary = STUDY_DIR / "results" / "phase5_h50_p10s2" / "summary.json"
    if h50_summary.exists():
        outs.append(
            _plot_anytime_curves(
                h50_summary,
                PLOTS_DIR / "h11_50_p10s2_anytime_curves.png",
                "Zero-Shot Extrapolation on Unseen h11=50 Favorable (10 Polytopes x 2 Starts = 20 Paired Starts)",
                inset_xlim=(240, 1020),
                inset_ylim=(23.8, 30.2),
            )
        )
    for p in outs:
        print(f"GENERATED {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
