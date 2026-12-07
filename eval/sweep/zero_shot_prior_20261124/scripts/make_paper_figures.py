"""Generate self-contained diagnostic and benchmark PDF figures in paper/images/ for CYJump."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))

from core.two_face_geometry_v2 import collate_v2_states  # noqa: E402
from eval.algorithm.cyopt_ga import CyoptEncoding  # noqa: E402
from eval.algorithm.surrogate_face_befs import (  # noqa: E402
    SurrogateEnsembleScorer,
    _draw_uniform_single_face_pool,
    build_dpp_similarity_kernel,
    select_dpp_greedy_map,
)
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows  # noqa: E402
from mdp.cy_state_record import canonical_simplices, two_face_restrictions  # noqa: E402

STUDY_DIR = REPO_ROOT / "eval" / "sweep" / "zero_shot_prior_20261124"
MO_STUDY_DIR = REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129"
OUT_DIR = REPO_ROOT / "paper" / "images"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.8,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.9,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 8.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


MAIN_STYLES = {
    "r2_dpp_map": ("CYJump (Ours)", "#1d4ed8", "-", 2.5, "o"),
    "face_mutation_befs": ("Uniform Face-Jump BeFS", "#dc2626", "--", 1.9, "s"),
    "cyopt_ga_cached": ("CYOpt (Cached)", "#16a34a", "-.", 1.85, "^"),
    "cyopt_ga": ("CYOpt", "#65a30d", ":", 1.65, "v"),
    "best_first": ("Elementary Flip BeFS", "#64748b", ":", 1.65, "d"),
}


def make_fig_diag_macro_jump() -> Path:
    diag = json.loads((STUDY_DIR / "results" / "review_ablations" / "method_diagnostics.json").read_text())
    s35 = json.loads((STUDY_DIR / "results" / "concern1_ood_h35" / "summary.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.25), dpi=300)

    # Panel (a): Real Intra-Face Shortest Bistellar Flip Valley vs 1-Step Macro-Jump
    ve = diag["flip_valley"]["valley_example"]
    ys = ve["path_lnV"]
    xs = list(range(len(ys)))
    ax1.plot(xs, ys, color="#64748b", lw=2.2, marker="o", ms=5.8, zorder=4, label="Shortest 2D Flip Path (5 Flips)")
    ax1.axhline(ys[0], color="#94a3b8", ls=":", lw=1.2)
    # Highlight dip below start
    dip_idx = [i for i, v in enumerate(ys) if v < ys[0]]
    ax1.scatter(dip_idx, [ys[i] for i in dip_idx], color="#dc2626", s=52, zorder=6, label="Non-Monotone Valley (< $\\mathcal{T}_0$)")
    # Direct 1-step macro-jump arrow
    ax1.annotate(
        "",
        xy=(xs[-1], ys[-1]),
        xytext=(xs[0], ys[0]),
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.55", color="#1d4ed8", lw=2.3, ls="--", connectionstyle="arc3,rad=-0.24"),
    )
    ax1.text(0.85, 12.50, "1-Step Single-Face\nMacro-Jump ($+2.06$)", color="#1d4ed8", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"Flip {i}" if i > 0 else "$\\mathcal{T}_0$" for i in xs], fontsize=8.3)
    ax1.set_ylabel("Exact $\\ln \\mathcal{V}_{\\cup}$ ($h^{1,1}=30$, Face #37)")
    ax1.set_xlabel("Intra-Face Elementary Flip Sequence")
    ax1.set_ylim(10.25, 13.25)
    ax1.set_title("(a) Intra-Face Flip Valley vs. Macro-Jump", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.7)
    ax1.grid(True, alpha=0.24)

    # Panel (b): Global Cone Regularity vs Simultaneously Mutated Faces m
    m_keys = ["1", "2", "3", "5", "8", "-1"]
    x_pos = np.arange(len(m_keys))
    x_lbls = ["1\n(CYJump)", "2", "3", "5", "8", "$L/2$\n(Crossover)"]
    reg_styles = [
        ("h30", "$h^{1,1}=30$", "#0284c7", "o"),
        ("h35", "$h^{1,1}=35$", "#1d4ed8", "s"),
        ("h50", "$h^{1,1}=50$", "#1e3a8a", "^"),
    ]
    for tag, lbl, col, mk in reg_styles:
        vals = [100.0 * diag["multiface_regularity"][tag][k] for k in m_keys]
        ax2.plot(x_pos, vals, label=lbl, color=col, lw=2.0, marker=mk, ms=4.8)
    ax2.axvspan(-0.32, 0.32, color="#dbeafe", alpha=0.55, zorder=0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_lbls, fontsize=8.1)
    ax2.set_ylim(20, 96)
    ax2.set_ylabel("Global Regularity Survival (%)")
    ax2.set_xlabel("Simultaneously Mutated 2-Faces ($m$)")
    ax2.set_title("(b) Cone Validity vs. Mutation Radius", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax2.grid(True, alpha=0.24)

    # Panel (c): Unguided Search Backbone Comparison on h11=35
    for k, lbl, col, ls, lw, mk in [
        ("face_mutation_befs", "Single-Face Jump BeFS (23.48)", "#dc2626", "--", 2.2, "s"),
        ("cyopt_ga_cached", "Multi-Face GA Cached (22.97)", "#16a34a", "-.", 1.9, "^"),
        ("best_first", "Two-Face Elementary Flip BeFS (21.38)", "#64748b", ":", 2.0, "d"),
    ]:
        curve = s35["methods"][k]["curve"]
        xs_c = sorted(int(x) for x in curve.keys())
        ys_c = [curve[str(x)]["mean"] for x in xs_c]
        lo_c = [curve[str(x)]["ci_low"] for x in xs_c]
        hi_c = [curve[str(x)]["ci_high"] for x in xs_c]
        ax3.plot(xs_c, ys_c, label=lbl, color=col, ls=ls, lw=lw, marker=mk, ms=4.3)
        ax3.fill_between(xs_c, lo_c, hi_c, color=col, alpha=0.10)
    ax3.set_xlabel("Unique Oracle Evaluations (Budget $B$)")
    ax3.set_ylabel("Mean Best $\\ln \\mathcal{V}_{\\cup}$ ($h^{1,1}=35$)")
    ax3.set_title("(c) Search Operator Impact (No Prior)", fontweight="bold")
    ax3.legend(loc="lower right", frameon=True, fontsize=7.7)
    ax3.grid(True, alpha=0.24)

    plt.tight_layout()
    out = OUT_DIR / "diag_macro_jump.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_diag_value_vs_ranking() -> Path:
    diag = json.loads((STUDY_DIR / "results" / "review_ablations" / "method_diagnostics.json").read_text())
    ml = json.loads((STUDY_DIR / "results" / "review_ablations" / "standard_ml_metrics.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.25), dpi=300)

    # Panel (a): True lnV vs Direct Value Regression Predicted y_hat across scales
    cal = ml["value_calibration"]
    sc_styles = [
        ("h20", "Train Scale $h^{1,1}=20$", "#38bdf8", 0.35),
        ("h25", "Train Scale $h^{1,1}=25$", "#0284c7", 0.35),
        ("h30", "Train Scale $h^{1,1}=30$", "#1d4ed8", 0.38),
        ("h50", "Zero-Shot $h^{1,1}=50$ (Bias $-4.61$)", "#dc2626", 0.45),
    ]
    for k, lbl, col, al in sc_styles:
        yt = np.asarray(cal[k]["yt_sample"])
        yp = np.asarray(cal[k]["yp_sample"])
        ax1.scatter(yt, yp, color=col, alpha=al, s=13, edgecolors="none", label=lbl)
    ax1.plot([6, 32], [6, 32], color="#0f172a", ls="--", lw=1.3, label="Ideal Calibration ($\\hat{y}=y$)")
    ax1.set_xlim(6.5, 31.5)
    ax1.set_ylim(6.5, 31.5)
    ax1.set_xlabel("True Objective $y = \\ln \\mathcal{V}_{\\cup}$")
    ax1.set_ylabel("Predicted Value $\\hat{y}_{\\theta}(q)$ (MSE GNN)")
    ax1.set_title("(a) OOD Shift Breaks Value Regression", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)
    ax1.grid(True, alpha=0.24)

    # Panel (b): Heavy Left-Tail Skew of Single-Step dlnV in Expansion Pools
    dlnv_s = np.asarray(diag["lnv_scale_and_variance"]["h30"]["sample_dlnv"])
    dlnv_clip = np.clip(dlnv_s, -3.5, 2.2)
    bins = np.linspace(-3.5, 2.2, 46)
    neg_mask = dlnv_clip <= 0.0
    pos_mask = dlnv_clip > 0.0
    counts_all, edges = np.histogram(dlnv_clip, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w_bar = edges[1] - edges[0]
    ax2.bar(
        centers[centers <= 0],
        counts_all[centers <= 0],
        width=w_bar * 0.94,
        color="#94a3b8",
        alpha=0.72,
        label="Volume-Reducing Moves (72%\u201393.5%)",
    )
    ax2.bar(
        centers[centers > 0],
        counts_all[centers > 0],
        width=w_bar * 0.94,
        color="#1d4ed8",
        alpha=0.82,
        label="Improving Right Tail ($\\Delta \\ln \\mathcal{V}_{\\cup} > 0$)",
    )
    ax2.axvline(0.0, color="#dc2626", ls="--", lw=1.4)
    ax2.set_xlim(-3.5, 2.2)
    ax2.set_xlabel("Single-Move Change $\\Delta \\ln \\mathcal{V}_{\\cup}(q' \\mid q)$")
    ax2.set_ylabel("Empirical Density")
    ax2.set_title("(b) Left-Tail Asymmetry of Candidate Pools", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax2.grid(True, alpha=0.24)

    # Panel (c): Identical GNN Trained with Value Regression vs Ranking (Zero-Shot h11=50)
    h50z = ml["h50_zeroshot"]
    loss_bars = [
        ("Uniform\nRandom", "random", "#64748b"),
        ("Direct Value\nMSE", "v2_raw_mse_s0", "#dc2626"),
        ("Pool-Std.\nMSE", "v2_std_mse_s0", "#f97316"),
        ("Uniform\nPairwise", "v2_pair_unif_s0", "#0284c7"),
        ("Top-Heavy\nRanking", "v2_pair_top_s0", "#1d4ed8"),
    ]
    xb = np.arange(len(loss_bars))
    means = [h50z[k]["hit25_opt"]["mean"] for _, k, _ in loss_bars]
    los = [h50z[k]["hit25_opt"]["mean"] - h50z[k]["hit25_opt"]["ci_low"] for _, k, _ in loss_bars]
    his = [h50z[k]["hit25_opt"]["ci_high"] - h50z[k]["hit25_opt"]["mean"] for _, k, _ in loss_bars]
    ndcgs = [h50z[k]["ndcg_pool"]["mean"] for _, k, _ in loss_bars]
    cols = [c for _, _, c in loss_bars]
    ax3.bar(xb, means, yerr=[los, his], color=cols, width=0.56, capsize=3.5, alpha=0.90, ecolor="#1e293b")
    ax3.set_xticks(xb)
    ax3.set_xticklabels([lbl for lbl, _, _ in loss_bars], fontsize=8.0)
    ax3.set_ylim(0.0, 0.66)
    ax3.set_ylabel("Best-Candidate Hit@25% ($h^{1,1}=50$ Zero-Shot)")
    ax3.set_title("(c) Value Regression vs. Ranking (Same GNN)", fontweight="bold")
    ax3.grid(axis="y", alpha=0.24)
    for xi, (m, nd) in enumerate(zip(means, ndcgs)):
        ax3.text(
            xi,
            m + his[xi] + 0.015,
            f"{m:.3f}\n(NDCG {nd:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if xi == len(loss_bars) - 1 else "normal",
        )

    plt.tight_layout()
    out = OUT_DIR / "diag_value_vs_ranking.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_dpp_diagnostic() -> Path:
    ckpts = [str(STUDY_DIR / "checkpoints" / "phase4" / f"r2_v2_s{i}.pt") for i in range(3)]
    dev_str = "cuda:4" if torch.cuda.is_available() and torch.cuda.device_count() > 4 else "cpu"
    scorer = SurrogateEnsembleScorer(ckpts, device=dev_str)
    rows = load_cy_sample_rows(str(REPO_ROOT / "data/cy/favorable_25_30_v1/dev/h11_30.samples.jsonl"), max_rows=10)

    raw_cos_diff = []
    delta_cos_same, delta_cos_diff = [], []
    topm_unique_faces, dpp_unique_faces = [], []

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows,
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        for p_i, row in enumerate(rows):
            p_idx = int(row["polytope_index"])
            starts = [s for s in col.initial_states if s.point_config_index == p_idx][:2]
            enc = CyoptEncoding(starts, seed=100 + p_idx, max_points=12, samples=1000)
            cb = enc.metadata["face_triangulations"]
            interesting = [f for f, e in enumerate(cb) if len(e) > 1]
            if len(interesting) < 4:
                continue
            canon_faces = canonical_simplices(starts[0].configuration.two_face_labels)
            canon_idx = {lbl: i for i, lbl in enumerate(canon_faces)}
            poly_faces = enc.polytope.faces(2)
            pos_to_canon = [canon_idx[tuple(sorted(int(v) for v in poly_faces[f].labels))] for f in interesting]
            cb_canon = [tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in cb[f]) for f in interesting]

            for s_i, st in enumerate(starts):
                pdna = tuple(enc.initial_dna[st.key])
                prest = two_face_restrictions(st.configuration, st.simplices)
                rng = np.random.default_rng(1000 * p_i + s_i)
                draws = _draw_uniform_single_face_pool(pdna, enc.bounds, {pdna}, 128, rng)
                muts = [(pos_to_canon[pos], cb_canon[pos][val]) for pos, val, _ in draws]
                faces = np.array([pos_to_canon[pos] for pos, _, _ in draws])

                p_graph = scorer.builder.build_from_restrictions(st.configuration, prest)
                c_graphs = scorer.builder.build_parent_and_children_from_restrictions(st.configuration, prest, muts)
                batch = collate_v2_states([p_graph, *c_graphs]).to(scorer.device)
                raw_es, del_es, scs = [], [], []
                with torch.no_grad():
                    for m in scorer.models:
                        sc, _, emb = m(batch)
                        sc_c = sc[1:].double().cpu().numpy()
                        sc_c = (sc_c - sc_c.mean()) / (sc_c.std() + 1e-8)
                        scs.append(sc_c)
                        re = emb[1:].double().cpu().numpy()
                        re /= np.linalg.norm(re, axis=1, keepdims=True) + 1e-12
                        raw_es.append(re)
                        de = (emb[1:] - emb[0:1]).double().cpu().numpy()
                        de /= np.linalg.norm(de, axis=1, keepdims=True) + 1e-12
                        del_es.append(de)
                mean_sc = np.mean(scs, axis=0)
                raw_cat = np.concatenate(raw_es, axis=1)
                raw_cat /= np.linalg.norm(raw_cat, axis=1, keepdims=True) + 1e-12
                del_cat = np.concatenate(del_es, axis=1)
                del_cat /= np.linalg.norm(del_cat, axis=1, keepdims=True) + 1e-12

                rcos = raw_cat @ raw_cat.T
                dcos = del_cat @ del_cat.T
                iu = np.triu_indices(len(faces), k=1)
                same_m = faces[iu[0]] == faces[iu[1]]
                raw_cos_diff.extend(rcos[iu][~same_m].tolist())
                delta_cos_same.extend(dcos[iu][same_m].tolist())
                delta_cos_diff.extend(dcos[iu][~same_m].tolist())

                sel_top = np.argsort(-mean_sc)[:16]
                S_k = build_dpp_similarity_kernel(del_cat, sigma=0.7)
                sel_dpp = select_dpp_greedy_map(mean_sc, S_k, 16, 1.0, rng)
                topm_unique_faces.append(len(np.unique(faces[sel_top])))
                dpp_unique_faces.append(len(np.unique(faces[sel_dpp])))

    s35 = json.loads((STUDY_DIR / "results" / "concern1_ood_h35" / "summary.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.25), dpi=300)

    bins = np.arange(0.5, 17.5, 1.0)
    ax1.hist(
        topm_unique_faces,
        bins=bins,
        alpha=0.68,
        color="#f97316",
        edgecolor="#9a3412",
        label=f"Greedy Top-16 (mean={np.mean(topm_unique_faces):.1f} faces)",
    )
    ax1.hist(
        dpp_unique_faces,
        bins=bins,
        alpha=0.68,
        color="#1d4ed8",
        edgecolor="#1e3a8a",
        label=f"Perturbation DPP (mean={np.mean(dpp_unique_faces):.1f} faces)",
    )
    ax1.set_xlabel("Distinct Mutable 2-Faces Selected (out of $K=16$)")
    ax1.set_ylabel("Number of Initial Expansions")
    ax1.set_title("(a) Greedy Top-$K$ Face Collapse", fontweight="bold")
    ax1.set_xticks(range(1, 17, 2))
    ax1.legend(loc="upper right", frameon=True, fontsize=7.9)
    ax1.grid(axis="y", alpha=0.24)

    cbins = np.linspace(-1.0, 1.0, 42)
    ax2.hist(
        delta_cos_diff,
        bins=cbins,
        density=True,
        alpha=0.58,
        color="#64748b",
        label=f"Cross-Face $\\Delta\\hat{{\\psi}}$ ($\\mu={np.mean(delta_cos_diff):.2f}$)",
    )
    ax2.hist(
        delta_cos_same,
        bins=cbins,
        density=True,
        alpha=0.72,
        color="#1d4ed8",
        label=f"Same-Face $\\Delta\\hat{{\\psi}}$ ($\\mu={np.mean(delta_cos_same):.2f}$)",
    )
    ax2.axvline(
        float(np.mean(raw_cos_diff)),
        color="#dc2626",
        ls="--",
        lw=1.6,
        label=f"Raw Child $e(q')$ ($\\mu={np.mean(raw_cos_diff):.3f}$)",
    )
    ax2.set_xlabel("Pairwise Cosine Similarity")
    ax2.set_ylabel("Empirical Density")
    ax2.set_title("(b) Perturbation Geometry $\\Delta\\hat{\\psi}(q' \\mid q)$", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax2.grid(True, alpha=0.24)

    abl_styles = [
        ("r2_dpp_map", "CYJump: Perturbation DPP (24.30)", "#1d4ed8", "-", 2.5, "o"),
        ("r2_dpp_raw", "GNN + Raw-State DPP (23.88)", "#0ea5e9", "--", 1.85, "P"),
        ("mlp_dpp_map", "TabularMLP + Perturb. DPP (23.82)", "#8b5cf6", "-.", 1.85, "v"),
        ("r2_dpp_face_id", "GNN + Face-ID DPP (23.72)", "#0d9488", ":", 1.85, "s"),
        ("r2_top_m", "GNN + Greedy Top-$K$ (23.63)", "#f97316", "-.", 1.85, "^"),
        ("r2_plackett_luce", "GNN + Gumbel-Top-$K$ (23.58)", "#9333ea", ":", 1.75, "d"),
    ]
    for k, lbl, col, ls, lw, mk in abl_styles:
        curve = s35["methods"][k]["curve"]
        xs = sorted(int(x) for x in curve.keys() if int(x) >= 100)
        ys = [curve[str(x)]["mean"] for x in xs]
        ax3.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, ms=4.1)
    ax3.set_xlabel("Unique Oracle Evaluations ($B \\in [100, 1000]$)")
    ax3.set_ylabel("Mean Best $\\ln \\mathcal{V}_{\\cup}$ ($h^{1,1}=35$ OOD)")
    ax3.set_title("(c) Batch Selection Comparison ($h^{1,1}=35$)", fontweight="bold")
    ax3.grid(True, alpha=0.24)
    ax3.legend(loc="lower right", frameon=True, fontsize=7.4)

    plt.tight_layout()
    out = OUT_DIR / "dpp_motivation_and_ablation.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_main_anytime() -> Path:
    s30 = json.loads((STUDY_DIR / "results" / "concern1_test_h30" / "summary.json").read_text())
    s35 = json.loads((STUDY_DIR / "results" / "concern1_ood_h35" / "summary.json").read_text())
    s50 = json.loads((STUDY_DIR / "results" / "phase5_h50_p10s2" / "summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.35), dpi=300)
    configs = [
        (
            axes[0],
            s30,
            "(a) Held-Out In-Scale ($h^{1,1}=30$, 30 Starts)",
            ["r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached", "cyopt_ga", "best_first"],
            (220, 1020),
            (16.4, 20.8),
        ),
        (
            axes[1],
            s35,
            "(b) Zero-Shot OOD ($h^{1,1}=35$, 40 Starts)",
            ["r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached", "cyopt_ga", "best_first"],
            (220, 1020),
            (19.2, 24.6),
        ),
        (
            axes[2],
            s50,
            "(c) Zero-Shot Extreme Scale ($h^{1,1}=50$, 20 Starts)",
            ["r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached"],
            (220, 1020),
            (24.0, 29.5),
        ),
    ]
    shaded = {"r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached"}

    for idx_ax, (ax, s, title, order, in_xlim, in_ylim) in enumerate(configs):
        methods = s["methods"]
        axins = ax.inset_axes([0.46, 0.10, 0.50, 0.43])
        for k in order:
            lbl, col, ls, lw, mk = MAIN_STYLES[k]
            curve = methods[k]["curve"]
            xs = sorted(int(x) for x in curve.keys())
            ys = [curve[str(x)]["mean"] for x in xs]
            lo = [curve[str(x)]["ci_low"] for x in xs]
            hi = [curve[str(x)]["ci_high"] for x in xs]
            z = 6 if k == "r2_dpp_map" else 4
            ax.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, ms=4.3, zorder=z)
            if k in shaded:
                ax.fill_between(xs, lo, hi, color=col, alpha=0.11, zorder=z - 1)
            axins.plot(xs, ys, color=col, ls=ls, lw=lw * 0.86, marker=mk, ms=3.2, zorder=z)
        ax.set_title(title, fontweight="bold", pad=7)
        ax.set_xlabel("Unique Oracle Evaluations (Budget $B$)")
        if idx_ax == 0:
            ax.set_ylabel("Mean Best $\\ln \\mathcal{V}_{\\cup}$")
        ax.set_xlim(-20, 1025)
        ax.grid(True, alpha=0.24)
        axins.set_xlim(*in_xlim)
        axins.set_ylim(*in_ylim)
        axins.grid(True, alpha=0.22)
        axins.set_title("Zoom ($250 \\to 1000$)", fontsize=8.0)
        axins.tick_params(labelsize=7.8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=5,
        frameon=True,
        framealpha=0.95,
        fontsize=8.8,
    )
    plt.tight_layout()
    out = OUT_DIR / "main_anytime_curves.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_paired_and_h50() -> Path:
    raw30 = [json.loads(l) for l in (STUDY_DIR / "results" / "concern1_test_h30" / "rollouts.jsonl").read_text().splitlines() if l.strip()]
    raw35 = [json.loads(l) for l in (STUDY_DIR / "results" / "concern1_ood_h35" / "rollouts.jsonl").read_text().splitlines() if l.strip()]
    ml = json.loads((STUDY_DIR / "results" / "review_ablations" / "standard_ml_metrics.json").read_text())
    by_a: dict[str, dict[tuple[int, int], dict]] = {}
    for offset, rows in [(0, raw30), (100000, raw35)]:
        for r in rows:
            by_a.setdefault(r["algorithm"], {})[(offset + int(r["polytope_index"]), int(r["start_index"]))] = r

    keys = sorted(by_a["r2_dpp_map"].keys())
    pids = np.array([k[0] for k in keys])
    uniq = sorted(set(pids))
    idx_by_p = [np.nonzero(pids == p)[0] for p in uniq]
    brng = np.random.default_rng(0)
    bdraws = brng.integers(0, len(uniq), size=(2000, len(uniq)))
    ours_v = np.array([by_a["r2_dpp_map"][k]["best_lnV"] for k in keys])

    comps = [
        ("vs Elementary Flip BeFS", "best_first", "#64748b"),
        ("vs CYOpt", "cyopt_ga", "#65a30d"),
        ("vs CYOpt (Cached)", "cyopt_ga_cached", "#16a34a"),
        ("vs No Prior + Matroid", "uniform_face_strat_c1", "#e11d48"),
        ("vs Uniform Face-Jump BeFS", "face_mutation_befs", "#dc2626"),
        ("vs GNN + Face-ID DPP", "r2_dpp_face_id", "#0d9488"),
        ("vs GNN + Greedy Top-$K$", "r2_top_m", "#f97316"),
        ("vs TabularMLP + DPP", "mlp_dpp_map", "#8b5cf6"),
        ("vs GNN + Gumbel-Top-$K$", "r2_plackett_luce", "#9333ea"),
        ("vs TabularMLP + Top-$K$", "mlp_top_m", "#a855f7"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.55), dpi=300)
    rng = np.random.default_rng(42)
    ax1.axvline(0.0, color="#dc2626", ls="--", lw=1.25)
    for idx, (lbl, bname, col) in enumerate(comps):
        bv = np.array([by_a[bname][k]["best_lnV"] for k in keys])
        diffs = ours_v - bv
        sums = np.array([diffs[ix].sum() for ix in idx_by_p])
        cnts = np.array([len(ix) for ix in idx_by_p])
        bmeans = sums[bdraws].sum(axis=1) / cnts[bdraws].sum(axis=1)
        lo, hi = np.percentile(bmeans, [2.5, 97.5])
        mean_d = float(diffs.mean())
        pw = sum(1 for ix in idx_by_p if diffs[ix].mean() > 1e-6)
        pl = len(uniq) - pw
        jitter = rng.uniform(-0.18, 0.18, size=len(diffs))
        ax1.scatter(diffs, np.full_like(diffs, idx) + jitter, color=col, alpha=0.35, s=16, edgecolors="none")
        ax1.errorbar(
            mean_d,
            idx,
            xerr=[[mean_d - lo], [hi - mean_d]],
            fmt="o",
            color="#0f172a",
            ecolor="#0f172a",
            elinewidth=1.8,
            capsize=3.5,
            ms=4.8,
            zorder=5,
        )
        ax1.text(9.15, idx, f"{mean_d:+.2f} [{lo:+.2f},{hi:+.2f}] ({pw}/{pl})", va="center", fontsize=7.55)

    ax1.set_yticks(range(len(comps)))
    ax1.set_yticklabels([c[0] for c in comps], fontsize=8.4)
    ax1.set_xlabel("Paired Gain $\\Delta \\ln \\mathcal{V}_{\\cup}$ of CYJump (70 Starts / 35 Polytopes)")
    ax1.set_title("(a) Paired Gains Across Unseen Test Benchmarks ($h^{1,1}\\in\\{30,35\\}$)", fontweight="bold")
    ax1.set_xlim(-3.5, 15.4)
    ax1.grid(axis="x", alpha=0.24)

    h50z = ml["h50_zeroshot"]
    bars = [
        ("Uniform\nRandom", "random", "#64748b"),
        ("GBDT\n(113 Feat.)", "gbdt_ens3", "#d97706"),
        ("V1 GNN\n(No Circ.)", "v1_r1_s0", "#7c3aed"),
        ("Tabular\nMLP", "tabular_mlp_ens3", "#9333ea"),
        ("V2 GNN\n(Round 1)", "v2_r1_ens3", "#0284c7"),
        ("CYJump GNN\n(Round 2)", "v2_r2_ens3", "#1d4ed8"),
    ]
    xb = np.arange(len(bars))
    means_b = [h50z[k]["hit25_opt"]["mean"] for _, k, _ in bars]
    lo_b = [h50z[k]["hit25_opt"]["mean"] - h50z[k]["hit25_opt"]["ci_low"] for _, k, _ in bars]
    hi_b = [h50z[k]["hit25_opt"]["ci_high"] - h50z[k]["hit25_opt"]["mean"] for _, k, _ in bars]
    cols_b = [c for _, _, c in bars]
    ax2.bar(xb, means_b, yerr=[lo_b, hi_b], color=cols_b, width=0.56, capsize=3.5, alpha=0.90, ecolor="#1e293b")
    ax2.axhline(h50z["random"]["hit25_opt"]["mean"], color="#475569", ls=":", lw=1.1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars], fontsize=8.0)
    ax2.set_ylabel("Best-Candidate Hit@25% ($h^{1,1}=50$ Zero-Shot)")
    ax2.set_ylim(0.0, 0.66)
    ax2.set_title("(b) Zero-Shot Architecture & Ranker Scaling ($h^{1,1}=50$)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.24)
    for xi, m in enumerate(means_b):
        ax2.text(
            xi,
            m + hi_b[xi] + 0.015,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold" if xi == len(bars) - 1 else "normal",
        )

    plt.tight_layout()
    out = OUT_DIR / "ood_paired_and_h50_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig_multi_objective_anytime() -> Path:
    ax30 = json.loads((MO_STUDY_DIR / "results" / "max_lightest_axion_f" / "eval_test_h30" / "summary.json").read_text())
    ax35 = json.loads((MO_STUDY_DIR / "results" / "max_lightest_axion_f" / "eval_ood_h35" / "summary.json").read_text())
    ax50 = json.loads((MO_STUDY_DIR / "results" / "max_lightest_axion_f" / "eval_ood_h50" / "summary.json").read_text())

    mc30 = json.loads((MO_STUDY_DIR / "results" / "min_mori_cap" / "eval_ood_h30" / "summary.json").read_text())
    mc35 = json.loads((MO_STUDY_DIR / "results" / "min_mori_cap" / "eval_ood_h35" / "summary.json").read_text())
    mc50 = json.loads((MO_STUDY_DIR / "results" / "min_mori_cap" / "eval_ood_h50" / "summary.json").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.85), dpi=300)
    order = ["r2_dpp_map", "face_mutation_befs", "cyopt_ga_cached"]

    top_configs = [
        (axes[0, 0], ax30, "(a) Axion $f_{\\min}$: Held-Out $h^{1,1}=30$ (30 Starts)", (220, 1025), (-8.18, -6.78)),
        (axes[0, 1], ax35, "(b) Axion $f_{\\min}$: Zero-Shot $h^{1,1}=35$ (40 Starts)", (220, 1025), (-8.92, -7.72)),
        (axes[0, 2], ax50, "(c) Axion $f_{\\min}$: Zero-Shot $h^{1,1}=50$ (20 Starts)", (220, 1025), (-9.78, -8.38)),
    ]
    for idx_ax, (ax, s, title, in_xlim, in_ylim) in enumerate(top_configs):
        methods = s["methods"]
        axins = ax.inset_axes([0.44, 0.10, 0.52, 0.43])
        for k in order:
            lbl, col, ls, lw, mk = MAIN_STYLES[k]
            curve = methods[k]["curve_raw"]
            xs = sorted(int(x) for x in curve.keys())
            ys = [curve[str(x)]["mean"] for x in xs]
            lo = [curve[str(x)]["ci_low"] for x in xs]
            hi = [curve[str(x)]["ci_high"] for x in xs]
            z = 6 if k == "r2_dpp_map" else 4
            ax.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, ms=4.3, zorder=z)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.11, zorder=z - 1)
            axins.plot(xs, ys, color=col, ls=ls, lw=lw * 0.86, marker=mk, ms=3.2, zorder=z)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_xlabel("Unique Oracle Evaluations ($B \\leq 1000$)")
        if idx_ax == 0:
            ax.set_ylabel("Mean Best $\\ln(f_{\\min} / M_{\\mathrm{Pl}})$ ($\\uparrow$)")
        ax.set_xlim(-20, 1025)
        ax.grid(True, alpha=0.24)
        axins.set_xlim(*in_xlim)
        axins.set_ylim(*in_ylim)
        axins.set_xticks([250, 500, 750, 1000])
        axins.grid(True, alpha=0.22)
        axins.set_title("Zoom ($250 \\to 1000$)", fontsize=7.9)
        axins.tick_params(labelsize=7.6)

    bot_configs = [
        (axes[1, 0], mc30, "(d) Mori Cap: Zero-Shot $h^{1,1}=30$ (20 Starts)", (85, 515), (30.5, 38.8)),
        (axes[1, 1], mc35, "(e) Mori Cap: Zero-Shot $h^{1,1}=35$ (20 Starts)", (85, 515), (35.2, 43.5)),
        (axes[1, 2], mc50, "(f) Mori Cap: Zero-Shot $h^{1,1}=50$ ($2\\times$ Scale)", (85, 515), (51.0, 62.0)),
    ]
    for idx_ax, (ax, s, title, in_xlim, in_ylim) in enumerate(bot_configs):
        methods = s["methods"]
        axins = ax.inset_axes([0.44, 0.45, 0.52, 0.44])
        for k in order:
            lbl, col, ls, lw, mk = MAIN_STYLES[k]
            curve = methods[k]["curve_raw"]
            xs = sorted(int(x) for x in curve.keys())
            ys = [curve[str(x)]["mean"] for x in xs]
            lo = [curve[str(x)]["ci_low"] for x in xs]
            hi = [curve[str(x)]["ci_high"] for x in xs]
            z = 6 if k == "r2_dpp_map" else 4
            ax.plot(xs, ys, label=lbl, color=col, ls=ls, lw=lw, marker=mk, ms=4.3, zorder=z)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.11, zorder=z - 1)
            axins.plot(xs, ys, color=col, ls=ls, lw=lw * 0.86, marker=mk, ms=3.2, zorder=z)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_xlabel("Unique Oracle Evaluations ($B \\leq 500$)")
        if idx_ax == 0:
            ax.set_ylabel("Mean Best $N_{\\mathrm{Mori}}$ Rays ($\\downarrow$)")
        ax.set_xlim(-10, 512)
        ax.grid(True, alpha=0.24)
        axins.set_xlim(*in_xlim)
        axins.set_ylim(*in_ylim)
        axins.set_xticks([100, 200, 300, 400, 500])
        axins.grid(True, alpha=0.22)
        axins.set_title("Zoom ($100 \\to 500$)", fontsize=7.9)
        axins.tick_params(labelsize=7.6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=9.1,
    )
    plt.tight_layout()
    out = OUT_DIR / "multi_objective_anytime.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--only-multi-obj" in sys.argv:
        p = make_fig_multi_objective_anytime()
        print(f"SAVED {p} ({p.stat().st_size} bytes)")
        return
    for fn in (
        make_fig_diag_macro_jump,
        make_fig_diag_value_vs_ranking,
        make_fig_dpp_diagnostic,
        make_fig_main_anytime,
        make_fig_multi_objective_anytime,
        make_fig_paired_and_h50,
    ):
        p = fn()
        print(f"SAVED {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
