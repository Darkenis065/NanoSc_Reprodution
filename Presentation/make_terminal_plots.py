#!/usr/bin/env python3
"""
Generate retro monochrome, monospaced Terminal-theme figures for the Beamer
presentation directly from results/dft_data.json and results/elastic_summary.json.
"""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path("/home/darkenis/Programme/Nano_Simulation")
DATA_JSON = ROOT / "results" / "dft_data.json"
SUMM_JSON = ROOT / "results" / "elastic_summary.json"
FIG_DIR = ROOT / "Presentation" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_terminal_rc():
    plt.rcParams.update({
        "font.family": "monospace",
        "font.monospace": ["DejaVu Sans Mono", "Liberation Mono", "Courier New"],
        "mathtext.fontset": "cm",
        "axes.edgecolor": "black",
        "axes.linewidth": 1.15,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.labelcolor": "black",
        "axes.labelsize": 11.5,
        "axes.labelweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "grid.color": "#bdbdbd",
        "grid.linestyle": ":",
        "grid.linewidth": 0.75,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "black",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "legend.fontsize": 9.0,
        "savefig.dpi": 300,
    })


def style_ax(ax, title: str, xlabel: str, ylabel: str):
    ax.set_xlabel(xlabel, labelpad=5)
    ax.set_ylabel(ylabel, labelpad=5)
    # Inverse-video terminal header bar above each subplot
    ax.set_title(
        f" {title} ",
        loc="left",
        pad=7,
        color="white",
        backgroundcolor="black",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, which="major", zorder=0)
    ax.tick_params(top=True, right=True)


def style_legend(leg):
    leg.get_frame().set_linewidth(0.95)
    leg.get_frame().set_edgecolor("black")
    leg.get_frame().set_facecolor("white")


def main():
    set_terminal_rc()
    db = json.loads(DATA_JSON.read_text())
    summary = json.loads(SUMM_JSON.read_text())

    z_keys = sorted([k for k in summary if k.startswith("zgnr")], key=lambda k: db[k]["N"])
    a_keys = sorted([k for k in summary if k.startswith("agnr")], key=lambda k: db[k]["N"])
    bz = summary["bulk_zz"]
    ba = summary["bulk_ac"]

    # Distinct monochrome styles (clearly distinguishable in pure B&W)
    z_styles = [
        {"color": "black",   "ls": "-",               "marker": "s", "mfc": "black", "ms": 5.5, "lw": 1.45},
        {"color": "#222222", "ls": "--",              "marker": "^", "mfc": "white", "ms": 6.2, "lw": 1.35},
        {"color": "#3a3a3a", "ls": "-.",              "marker": "v", "mfc": "white", "ms": 6.2, "lw": 1.35},
        {"color": "#555555", "ls": (0, (4, 2, 1, 2)), "marker": "D", "mfc": "white", "ms": 5.2, "lw": 1.30},
        {"color": "#6e6e6e", "ls": ":",               "marker": "o", "mfc": "white", "ms": 5.5, "lw": 1.40},
    ]
    a_styles = [
        {"color": "black",   "ls": "-",               "marker": "s", "mfc": "black", "ms": 5.5, "lw": 1.45},
        {"color": "#2a2a2a", "ls": "--",              "marker": "^", "mfc": "white", "ms": 6.2, "lw": 1.35},
        {"color": "#4a4a4a", "ls": "-.",              "marker": "v", "mfc": "white", "ms": 6.2, "lw": 1.35},
        {"color": "#666666", "ls": ":",               "marker": "D", "mfc": "white", "ms": 5.2, "lw": 1.40},
    ]

    # =========================================================================
    # FIGURE 1: Stress-Strain Curves (ZGNRs & AGNRs vs Bulk)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.15), sharey=True)

    ax = axes[0]
    ax.plot(
        bz["eps_pre_pct"], bz["sig_pre_ev"],
        color="black", ls="-", lw=2.1, marker="o", mfc="black", ms=5.0,
        label="bulk (zigzag)", zorder=10,
    )
    for i, k in enumerate(z_keys):
        s = summary[k]
        N = db[k]["N"]
        st = z_styles[i]
        ax.plot(
            s["eps_pre_pct"], s["sig_pre_ev"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], mfc=st["mfc"], mec="black", mew=1.05, ms=st["ms"],
            label=f"N={N:2d} (W={s['W0_nm']:.2f} nm)",
        )
    style_ax(ax, "[A] ZGNRS :: UNIAXIAL STRESS-STRAIN", r"Axial Strain $\varepsilon_\parallel$ (%)", r"2D Stress $\sigma$ (eV/$\mathrm{\AA}^2$)")
    ax.set_xlim(0, 25.5)
    ax.set_ylim(0, 3.65)
    ax.annotate(
        "4-ZGNR peak\n3.34 eV/Å² (+43%)",
        xy=(22.0, 3.34), xytext=(2.2, 3.00),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_legend(ax.legend(loc="lower right", handlelength=2.4))

    ax = axes[1]
    ax.plot(
        ba["eps_pre_pct"], ba["sig_pre_ev"],
        color="black", ls="-", lw=2.1, marker="o", mfc="black", ms=5.0,
        label="bulk (armchair)", zorder=10,
    )
    for i, k in enumerate(a_keys):
        s = summary[k]
        N = db[k]["N"]
        st = a_styles[i]
        ax.plot(
            s["eps_pre_pct"], s["sig_pre_ev"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], mfc=st["mfc"], mec="black", mew=1.05, ms=st["ms"],
            label=f"N={N:2d} (W={s['W0_nm']:.2f} nm)",
        )
    style_ax(ax, "[B] AGNRS :: UNIAXIAL STRESS-STRAIN", r"Axial Strain $\varepsilon_\parallel$ (%)", "")
    ax.set_xlim(0, 22.5)
    ax.set_ylim(0, 3.65)
    ax.annotate(
        "collapse onto bulk;\nearlier fracture (16-18%)",
        xy=(16.0, 2.09), xytext=(6.2, 2.80),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_legend(ax.legend(loc="lower right", handlelength=2.4))

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "term_stress_strain.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Elastic Moduli vs. Width (E/Eb and D/Db)
    # =========================================================================
    zw = np.array([summary[k]["W0_nm"] for k in z_keys])
    aw = np.array([summary[k]["W0_nm"] for k in a_keys])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.95))

    # (a) E / E_b
    ax = axes[0]
    z_E = [summary[k]["E_nm"] / bz["E_nm"] for k in z_keys]
    a_E = [summary[k]["E_nm"] / ba["E_nm"] for k in a_keys]
    ax.axhline(1.0, color="#666666", ls=":", lw=1.2, label="bulk limit (1.00)")
    ax.plot(zw, z_E, "ks-", lw=1.6, ms=7.2, mfc="black", label="ZGNRs (DFT)")
    ax.plot(aw, a_E, "ko--", lw=1.5, ms=7.2, mfc="white", mew=1.4, label="AGNRs (DFT)")
    style_ax(ax, "[A] YOUNG'S MODULUS  E / E_b", r"Ribbon Width $W_0$ (nm)", r"Normalized $E / E_b$")
    ax.set_xlim(0.45, 2.65)
    ax.set_ylim(0.92, 1.38)
    ax.annotate(
        "4-ZGNR: 1.311\n(+31% vs bulk)",
        xy=(zw[0], z_E[0]), xytext=(1.08, 1.30),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_legend(ax.legend(loc="upper right"))

    # (b) D / D_b
    ax = axes[1]
    z_D2 = [summary[k]["D_quad_nm"] / bz["D_quad_nm"] for k in z_keys]
    a_D2 = [summary[k]["D_quad_nm"] / ba["D_quad_nm"] for k in a_keys]
    z_D1 = [summary[k]["D_nm"] / bz["D_nm"] for k in z_keys]
    a_D1 = [summary[k]["D_nm"] / ba["D_nm"] for k in a_keys]
    ax.axhline(1.0, color="#666666", ls=":", lw=1.2, label="bulk limit (1.00)")
    ax.plot(zw, z_D2, "ks-", lw=1.6, ms=7.2, mfc="black", label="ZGNRs (2-param fit)")
    ax.plot(aw, a_D2, "ko--", lw=1.5, ms=7.2, mfc="white", mew=1.4, label="AGNRs (2-param fit)")
    ax.plot(zw, z_D1, "k+", ms=7.0, mew=1.2, alpha=0.65, label="ZGNRs (1-param fit)")
    ax.plot(aw, a_D1, "kx", ms=6.2, mew=1.2, alpha=0.65, label="AGNRs (1-param fit)")
    style_ax(ax, "[B] THIRD-ORDER MODULUS  D / D_b", r"Ribbon Width $W_0$ (nm)", r"Normalized $D / D_b$")
    ax.set_xlim(0.45, 2.65)
    ax.set_ylim(0.88, 1.38)
    style_legend(ax.legend(loc="upper right", fontsize=8.3))

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "term_moduli_vs_width.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Fracture Strain & Intrinsic Strength vs. Width
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.95))

    # (a) eps_f / eps_f_b
    ax = axes[0]
    z_ef = [summary[k]["eps_f_pct"] / bz["eps_f_pct"] for k in z_keys]
    a_ef = [summary[k]["eps_f_pct"] / ba["eps_f_pct"] for k in a_keys]
    ax.axhline(1.0, color="#666666", ls=":", lw=1.2, label="bulk limit (1.00)")
    ax.plot(zw, z_ef, "ks-", lw=1.6, ms=7.2, mfc="black", label="ZGNRs (DFT)")
    ax.plot(aw, a_ef, "ko--", lw=1.5, ms=7.2, mfc="white", mew=1.4, label="AGNRs (DFT)")
    style_ax(ax, "[A] FRACTURE STRAIN  eps^f / eps^f_b", r"Ribbon Width $W_0$ (nm)", r"Normalized $\varepsilon^f / \varepsilon^f_b$")
    ax.set_xlim(0.45, 2.65)
    ax.set_ylim(0.78, 1.12)
    ax.annotate(
        "7-AGNR: 0.844\n(16.3% vs 19.3%)",
        xy=(aw[0], a_ef[0]), xytext=(1.22, 0.815),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_legend(ax.legend(loc="lower right"))

    # (b) F_f / F_f_b
    ax = axes[1]
    z_Ff = [summary[k]["F_f_nm"] / bz["F_f_nm"] for k in z_keys]
    a_Ff = [summary[k]["F_f_nm"] / ba["F_f_nm"] for k in a_keys]
    ax.axhline(1.0, color="#666666", ls=":", lw=1.2, label="bulk limit (1.00)")
    ax.plot(zw, z_Ff, "ks-", lw=1.6, ms=7.2, mfc="black", label="ZGNRs (DFT)")
    ax.plot(aw, a_Ff, "ko--", lw=1.5, ms=7.2, mfc="white", mew=1.4, label="AGNRs (DFT)")
    style_ax(ax, "[B] INTRINSIC STRENGTH  F^f / F^f_b", r"Ribbon Width $W_0$ (nm)", r"Normalized $F^f / F^f_b$")
    ax.set_xlim(0.45, 2.65)
    ax.set_ylim(0.90, 1.52)
    ax.annotate(
        "4-ZGNR: 1.434\n(paper: ~1.44)",
        xy=(zw[0], z_Ff[0]), xytext=(1.15, 1.41),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_legend(ax.legend(loc="upper right"))

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "term_fracture_vs_width.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Poisson's Ratio vs. Axial Strain (ZGNRs & AGNRs)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.10), sharey=True)

    ax = axes[0]
    ax.plot(
        bz["nu_pre_eps_pct"], bz["nu_pre"],
        color="black", ls="-", lw=2.0, marker="o", mfc="black", ms=4.8,
        label="bulk (zigzag)", zorder=10,
    )
    for i, k in enumerate(z_keys):
        s = summary[k]
        N = db[k]["N"]
        st = z_styles[i]
        ax.plot(
            s["nu_pre_eps_pct"], s["nu_pre"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], mfc=st["mfc"], mec="black", mew=1.05, ms=st["ms"],
            label=f"N={N:2d} (W={s['W0_nm']:.2f} nm)",
        )
    ax.annotate(
        "4-ZGNR peak\nε=6%, ν=0.376",
        xy=(6.0, 0.3765), xytext=(8.6, 0.362),
        fontsize=8.5, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    style_ax(ax, "[A] ZGNRS :: POISSON'S RATIO", r"Axial Strain $\varepsilon_\parallel$ (%)", r"Poisson's Ratio $\nu(\varepsilon)$")
    ax.set_xlim(0, 25.0)
    ax.set_ylim(0.05, 0.425)
    style_legend(ax.legend(loc="upper right", fontsize=8.0, handlelength=2.0))

    ax = axes[1]
    ax.plot(
        ba["nu_pre_eps_pct"], ba["nu_pre"],
        color="black", ls="-", lw=2.0, marker="o", mfc="black", ms=4.8,
        label="bulk (armchair)", zorder=10,
    )
    for i, k in enumerate(a_keys):
        s = summary[k]
        N = db[k]["N"]
        st = a_styles[i]
        ax.plot(
            s["nu_pre_eps_pct"], s["nu_pre"],
            color=st["color"], ls=st["ls"], lw=st["lw"],
            marker=st["marker"], mfc=st["mfc"], mec="black", mew=1.05, ms=st["ms"],
            label=f"N={N:2d} (W={s['W0_nm']:.2f} nm)",
        )
    style_ax(ax, "[B] AGNRS :: POISSON'S RATIO", r"Axial Strain $\varepsilon_\parallel$ (%)", "")
    ax.set_xlim(0, 21.5)
    ax.set_ylim(0.05, 0.42)
    style_legend(ax.legend(loc="upper right", fontsize=8.5, handlelength=2.2))

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "term_poisson.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 5: Validation (HF vs dE/dL + Spin Diagnostic on 4-ZGNR)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.85))

    ax = axes[0]
    val_cfg = [
        ("zgnr4",   "black",   "-",  "s", "4-ZGNR"),
        ("bulk_zz", "#333333", "--", "o", "bulk (zz)"),
        ("agnr7",   "#555555", "-.", "^", "7-AGNR"),
    ]
    for k, col, ls, mk, lbl in val_cfg:
        s = summary[k]
        ax.plot(s["eps_pre_pct"], s["sig_pre_ev"], color=col, ls=ls, lw=1.65, label=f"{lbl} (HF)")
        ax.plot(s["eps_pre_pct"], s["sig_pre_num_ev"], marker=mk, ls="none", color=col, mfc="white", mec="black", mew=1.05, ms=5.8, label=f"{lbl} (dE/dL)")
    style_ax(ax, "[A] HF STRESS VS NUMERICAL dE/dL", r"Axial Strain $\varepsilon_\parallel$ (%)", r"2D Stress $\sigma$ (eV/$\mathrm{\AA}^2$)")
    ax.set_xlim(0, 24.5)
    ax.set_ylim(0, 3.65)
    style_legend(ax.legend(loc="lower right", ncol=2, fontsize=8.0, columnspacing=0.9, handlelength=1.8))

    ax = axes[1]
    s4 = summary["zgnr4"]
    ax.plot(
        s4["nu_pre_eps_pct"], s4["nu_pre"],
        "ks-", mfc="black", ms=5.8, lw=1.55,
        label="4-ZGNR: nspin=1 (replicates peak)",
    )
    ax.plot(
        [2.0, 6.0], [0.2691, 0.2487],
        "k^--", mfc="white", mew=1.35, ms=7.8, lw=1.5,
        label="4-ZGNR: nspin=2 AFM edges",
    )
    ax.annotate(
        "6% anomaly\n(ν = 0.376)",
        xy=(6.0, 0.3765), xytext=(11.2, 0.345),
        fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0),
    )
    ax.annotate(
        "suppressed\n(ν = 0.249)",
        xy=(6.0, 0.2487), xytext=(1.2, 0.185),
        fontsize=8.5,
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.8, ls="--"),
        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9),
    )
    style_ax(ax, "[B] 4-ZGNR SPIN DIAGNOSTIC", r"Axial Strain $\varepsilon_\parallel$ (%)", r"Poisson's Ratio $\nu(\varepsilon)$")
    ax.set_xlim(0, 24.0)
    ax.set_ylim(0.09, 0.42)
    style_legend(ax.legend(loc="lower left", fontsize=8.4))

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "term_validation.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 5 Terminal-style figures in", FIG_DIR)


if __name__ == "__main__":
    main()
