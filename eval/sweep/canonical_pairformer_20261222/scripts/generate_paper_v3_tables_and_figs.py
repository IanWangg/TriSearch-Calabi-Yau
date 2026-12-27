"""Generate all V3 manuscript figures and LaTeX table rows (B=500, mean +- stderr, zero 95% CI)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

REPO = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
V3_ROOT = REPO / "eval/sweep/canonical_pairformer_20261222/results"
ART_DIR = V3_ROOT / "paper_v3_artifacts"
PAPER_IMG = REPO / "paper/images"
PAPER_SUP = REPO / "paper/supplement"

INK = "#192F4C"
TEAL = "#007871"
RUST = "#B74C1F"
SLATE = "#58738E"
GRID = "#DDE4EB"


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


def build_fig2_moves_b500() -> None:
    """Figure 2: Choosing the scale of a move, updated consistently to B=500."""
    _set_diag_rc()
    diag = json.loads((REPO / "eval/sweep/zero_shot_prior_20261124/results/review_ablations/method_diagnostics.json").read_text())
    fig, (a, b, c) = _diag_panels(["Five flips or one jump", "Joint feasibility", "Which move wins?"])

    y = np.array(diag["flip_valley"]["valley_example"]["path_lnV"])
    x = np.arange(len(y))
    a.axhline(y[0], color=SLATE, ls=":", lw=0.8)
    a.plot(x, y, color=SLATE, lw=1.25)
    a.scatter(x, y, c=np.where(y < y[0], RUST, INK), s=15, zorder=3)
    a.set(
        xlim=(-0.25, 5.26), ylim=(10.25, 13.22), xticks=x, yticks=[10.5, 11.5, 12.5],
        xlabel="Flips on one face", ylabel="Log volume",
    )
    a.annotate(
        "", xy=(x[-1], y[-1]), xytext=(0, y[0]),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.35, connectionstyle="arc3,rad=-0.34"),
    )
    a.text(0.18, 12.64, f"+{y[-1] - y[0]:.2f}", color=TEAL, weight="bold", fontsize=8)

    for h, color, marker in [(30, RUST, "o"), (35, SLATE, "s"), (50, TEAL, "^")]:
        rates = diag["multiface_regularity"][f"h{h}"]
        b.plot(
            range(6), [100 * rates[k] for k in ("1", "2", "3", "5", "8", "-1")],
            color=color, lw=1.15, marker=marker, ms=3.1, label=f"$h={h}$",
        )
    b.set(
        xticks=range(6), xticklabels=["1", "2", "3", "5", "8", "Half"],
        ylim=(20, 94), yticks=[30, 50, 70, 90],
        xlabel="Faces resampled", ylabel="Feasible proposals",
    )
    b.yaxis.set_major_formatter(PercentFormatter(100))
    b.legend(loc="upper right", handlelength=1.4, handletextpad=0.4, borderaxespad=0, labelspacing=0.23)

    # Panel (c): Uniform Jump vs Elementary Flip at B=500
    c.grid(False)
    c.grid(axis="x", color=GRID, lw=0.5)
    c.spines["left"].set_visible(False)
    for i, (h, split) in enumerate([(30, "concern1_test_h30"), (35, "concern1_ood_h35")]):
        rows = [json.loads(l) for l in (REPO / f"eval/sweep/zero_shot_prior_20261124/results/{split}/rollouts.jsonl").read_text().splitlines() if l.strip()]
        vals = {}
        for r in rows:
            if r["algorithm"] in ("face_mutation_befs", "best_first"):
                vals.setdefault((int(r["polytope_index"]), int(r["start_index"])), {})[r["algorithm"]] = float(r["curve"]["500"])
        polys = sorted({p for p, _ in vals})
        d = np.array([
            0.5 * ((vals[(p, 0)]["face_mutation_befs"] - vals[(p, 0)]["best_first"]) +
                   (vals[(p, 1)]["face_mutation_befs"] - vals[(p, 1)]["best_first"]))
            for p in polys
        ])
        wins = int(np.sum(d > 0))
        losses = int(np.sum(d < 0))
        for left, n, color, label in [(0, wins, TEAL, "Uniform Jump"), (wins, losses, RUST, "Flip")]:
            c.barh(1 - i, n, left=left, height=0.62, color=color, label=label if not i else None)
            if n:
                c.text(left + n / 2, 1 - i, str(n), ha="center", va="center", color="white", weight="bold")
    c.set(
        yticks=[1, 0], yticklabels=["$h=30$", "$h=35$"], ylim=(-0.55, 2.04),
        xlim=(0, 20), xticks=range(0, 21, 5), xlabel="Polytopes won at 500 queries",
    )
    c.legend(loc="upper center", ncol=2, handlelength=1.1, handletextpad=0.45, columnspacing=1.1, borderaxespad=0)
    fig.savefig(PAPER_IMG / "design_search_wins_b500.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def build_fig3_ranking_v3() -> None:
    """Figure 3: V3 MSE calibration shift + zero-shot h=50 NDCG & Hit@25% (mean +- stderr)."""
    _set_diag_rc()
    cal = json.loads((V3_ROOT / "volume_r2_v3_loss_ablation/v3_raw_mse_calibration.json").read_text())
    off = json.loads((ART_DIR / "h50_loss_ablation_exact_se.json").read_text())

    fig, (a, b, c) = _diag_panels(["Calibration by scale", "Pool NDCG@$k$ at $h=50$", "Best child retained"])

    # (a) Direct MSE regression calibration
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

    # (b) Pool NDCG@k (mean +- 1 stderr across 10 polytopes)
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

    # (c) Hit@25% (mean +- 1 stderr across 10 polytopes)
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
    fig.savefig(PAPER_IMG / "design_ranking_v3.pdf", metadata={"CreationDate": None})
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


def write_latex_tables() -> None:
    summary = json.loads((ART_DIR / "master_summary_b500.json").read_text())
    off = json.loads((ART_DIR / "h50_loss_ablation_exact_se.json").read_text())

    task_labels = {
        "volume": "Volume",
        "axion": "Axion",
        "mori": "Mori",
        "wgc": "Axion WGC",
    }

    # 1. Table 1 (v3_main_rows.tex): Task, h, N, @100 (CYOpt, Uniform, CYJump), @500 (CYOpt, Uniform, CYJump)
    rows_main = []
    for ti, task in enumerate(("volume", "axion", "mori", "wgc")):
        if ti > 0:
            rows_main.append(r"\midrule")
        for si, h in enumerate((30, 35, 50)):
            blk = summary[task][f"h{h}"]
            n_runs = blk["n_runs"]
            t_col = task_labels[task] if si == 0 else ""
            cells = []
            for ck in ("100", "500"):
                c = blk["checkpoints"][ck]
                vals = {m: c[m]["raw"]["mean"] for m in ("cyopt", "uniform", "cyjump")}
                best_m = max(vals, key=vals.get)
                for m in ("cyopt", "uniform", "cyjump"):
                    s = _fmt_pm(c[m]["raw"]["mean"], c[m]["raw"]["stderr"], dec=3, bold=(m == best_m))
                    cells.append(s)
            rows_main.append(f"{t_col} & {h} & {n_runs} & " + " & ".join(cells) + r" \\")
    # Strip trailing \\ on last line to match main_new.tex style (we'll avoid double \\ inside main_new.tex!)
    _write_rows(PAPER_SUP / "v3_main_rows.tex", rows_main)

    # 2. Table 2 (v3_pooled_rows.tex): Extrapolation beyond training scales (30 OOD polytopes / 60 runs each)
    # Columns: Task | Queries | Gain vs Uniform | Gain vs CYOpt | Norm. Gap Closure (CYJump / Uniform / CYOpt)
    rows_pooled = []
    for ti, task in enumerate(("volume", "axion", "mori", "wgc")):
        if ti > 0:
            rows_pooled.append(r"\midrule")
        blk = summary[task]["pooled_ood"]
        for qi, ck in enumerate(("100", "500")):
            c = blk["checkpoints"][ck]
            t_col = task_labels[task] if qi == 0 else ""
            gu = c["paired"]["cyjump_vs_uniform"]["run"]
            gc = c["paired"]["cyjump_vs_cyopt"]["run"]
            clos_j = c["cyjump"]["norm_closure_500"]
            clos_u = c["uniform"]["norm_closure_500"]
            clos_c = c["cyopt"]["norm_closure_500"]
            best_c = max(clos_j["mean"], clos_u["mean"], clos_c["mean"])
            def _b(x):
                return _fmt_pct_pm(x["mean"], x["stderr"], bold=(abs(x["mean"] - best_c) < 1e-9))
            rows_pooled.append(
                f"{t_col} & {ck} & {_fmt_pm(gu['mean'], gu['stderr'], 3, True)} & "
                f"{_fmt_pm(gc['mean'], gc['stderr'], 3, True)} & "
                f"{_b(clos_j)} & {_b(clos_u)} & {_b(clos_c)} \\\\"
            )
    _write_rows(PAPER_SUP / "v3_pooled_rows.tex", rows_pooled)

    # 3. Table 3 (v3_exact_rows.tex): Pooled OOD CYJump vs Exact Score across all 4 tasks
    rows_exact = []
    for ti, task in enumerate(("volume", "axion", "mori", "wgc")):
        if ti > 0:
            rows_exact.append(r"\midrule")
        blk = summary[task]["pooled_ood"]
        for qi, ck in enumerate(("100", "500")):
            c = blk["checkpoints"][ck]
            t_col = task_labels[task] if qi == 0 else ""
            ex = c["exact"]["raw"]
            cj = c["cyjump"]["raw"]
            g = c["paired"]["cyjump_vs_exact"]["run"]
            wtl = c["paired"]["cyjump_vs_exact"]["poly_wtl"]
            rows_exact.append(
                f"{t_col} & {ck} & {_fmt_pm(ex['mean'], ex['stderr'])} & "
                f"{_fmt_pm(cj['mean'], cj['stderr'], bold=True)} & "
                f"{_fmt_pm(g['mean'], g['stderr'], 3, True)} & {wtl[0]}/{wtl[1]}/{wtl[2]} \\\\"
            )
    _write_rows(PAPER_SUP / "v3_exact_rows.tex", rows_exact)

    # 4. Appendix Table (v3_exact_scale_rows.tex): All 12 cells CYJump - Exact Score
    rows_ex_sc = []
    for ti, task in enumerate(("volume", "axion", "mori", "wgc")):
        if ti > 0:
            rows_ex_sc.append(r"\midrule")
        for si, h in enumerate((30, 35, 50)):
            blk = summary[task][f"h{h}"]
            t_col = task_labels[task] if si == 0 else ""
            g100 = blk["checkpoints"]["100"]["paired"]["cyjump_vs_exact"]["run"]
            g500 = blk["checkpoints"]["500"]["paired"]["cyjump_vs_exact"]["run"]
            w500 = blk["checkpoints"]["500"]["paired"]["cyjump_vs_exact"]["poly_wtl"]
            rows_ex_sc.append(
                f"{t_col} & {h} & {blk['n_runs']} & "
                f"{_fmt_pm(g100['mean'], g100['stderr'], 3, True)} & "
                f"{_fmt_pm(g500['mean'], g500['stderr'], 3, True)} & "
                f"{w500[0]}/{w500[1]}/{w500[2]} \\\\"
            )
    _write_rows(PAPER_SUP / "v3_exact_scale_rows.tex", rows_ex_sc)

    # 5. Appendix Table (v3_offline_rows.tex): Offline h=50 zero-shot ranking loss ablation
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
    _write_rows(PAPER_SUP / "v3_offline_rows.tex", rows_off)

    # 6. Appendix Table (v3_instance_rows.tex): Per-polytope paired gains (CYJump - Uniform Jump) at 100 and 500
    # Load static V, L, S metadata from paper/supplement/instances.csv
    inst_meta = {}
    with (PAPER_SUP / "instances.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            inst_meta[(int(r["h"]), int(r["polytope_index"]))] = (int(r["vertices"]), int(r["mutable_faces"]), int(r["sampled_faces"]))

    # Reload raw runs to compute per-polytope mean gain
    import sys
    sys.path.insert(0, str(REPO / "eval/sweep/canonical_pairformer_20261222/scripts"))
    from build_paper_v3_artifacts import load_all_runs, _curve_of
    all_runs = load_all_runs()

    rows_inst = []
    for h in (30, 35, 50):
        polys = sorted({p for p, _ in all_runs[("volume", h, "cyjump")]})
        for p in polys:
            v_cnt, l_cnt, s_cnt = inst_meta[(h, p)]
            cols = [str(h), str(p), str(v_cnt), str(l_cnt), str(s_cnt)]
            for task in ("volume", "axion", "mori", "wgc"):
                if (p, 0) not in all_runs[(task, h, "cyjump")]:
                    cols.extend(["---", "---"])
                else:
                    for ck in ("100", "500"):
                        d = np.mean([
                            _curve_of(all_runs[(task, h, "cyjump")][(p, s)], ck)
                            - _curve_of(all_runs[(task, h, "uniform")][(p, s)], ck)
                            for s in (0, 1)
                        ])
                        cols.append(f"{d:+.3f}")
            rows_inst.append(" & ".join(cols) + r" \\")
    _write_rows(PAPER_SUP / "v3_instance_rows.tex", rows_inst)


def main() -> None:
    build_fig2_moves_b500()
    build_fig3_ranking_v3()
    shutil.copy2(ART_DIR / "figures/quota_pool.pdf", PAPER_IMG / "quota_pool_v3.pdf")
    shutil.copy2(ART_DIR / "figures/search_curves_vol_axion.pdf", PAPER_IMG / "search_curves_vol_axion.pdf")
    shutil.copy2(ART_DIR / "figures/search_curves_mori_wgc.pdf", PAPER_IMG / "search_curves_mori_wgc.pdf")
    write_latex_tables()
    print("[DONE] Generated all 5 V3 PDF figures and 6 LaTeX table row files.")


if __name__ == "__main__":
    main()
