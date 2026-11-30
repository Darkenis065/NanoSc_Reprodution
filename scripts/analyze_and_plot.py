#!/usr/bin/env python3
"""
Post-processing, elastic-constant extraction, dE/dL vs Hellmann-Feynman cross-check,
CSV export, and publication-quality figure generation replicating all DFT results of:
Kalosakas, Lathiotakis & Papagelis, Materials 2021, 14, 5042.
"""
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gnr_tools import EV_PER_ANG2_TO_N_PER_M

ROOT = Path("/home/darkenis/Programme/Nano_Simulation")
RESULTS_JSON = ROOT / "results" / "dft_data.json"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_numerical_stress(pts: List[Dict], w0_ang: float) -> np.ndarray:
    """Compute nominal 2D stress (eV/A^2) from (1/W0) * dE/dL via central/end differences."""
    L = np.array([p["L_par_ang"] for p in pts], dtype=float)
    E = np.array([p["energy_ev"] for p in pts], dtype=float)
    if len(L) < 2:
        return np.zeros_like(L)
    dEdL = np.gradient(E, L, edge_order=2 if len(L) >= 3 else 1)
    return dEdL / w0_ang


def extract_elastic_properties(entry: Dict) -> Dict:
    """
    Extract E, D, eps_f, F_f, nu(1%), and pre-fracture curves following
    Kalosakas et al. (Materials 2021, 14, 5042) Sections 3.1-3.6.
    """
    pts = entry["points"]
    eps = np.array([p["strain"] for p in pts], dtype=float)
    sig_ev = np.array([p["stress_2d_ev_ang2"] for p in pts], dtype=float)
    sig_nm = np.array([p["stress_2d_n_m"] for p in pts], dtype=float)
    sig_num_ev = compute_numerical_stress(pts, entry["W0_ang"])

    # Locate stress maximum (fracture point)
    imax = int(np.argmax(sig_ev))
    eps_f_grid = float(eps[imax])
    F_f_grid_ev = float(sig_ev[imax])
    F_f_grid_nm = float(sig_nm[imax])

    # Local quadratic fit around the stress maximum (Fthenakis & Lathiotakis 2015, Sec. 3.2)
    eps_f = eps_f_grid
    F_f_ev = F_f_grid_ev
    F_f_nm = F_f_grid_nm
    if 1 <= imax < len(eps) - 1:
        idx = [imax - 1, imax, imax + 1]
        coeffs = np.polyfit(eps[idx], sig_ev[idx], 2)
        if coeffs[0] < 0:
            eps_peak = -coeffs[1] / (2.0 * coeffs[0])
            if eps[imax - 1] <= eps_peak <= eps[imax + 1]:
                eps_f = float(eps_peak)
                F_f_ev = float(np.polyval(coeffs, eps_peak))
                F_f_nm = F_f_ev * EV_PER_ANG2_TO_N_PER_M

    # Pre-fracture mask (up to and including imax)
    pre_idx = np.arange(0, imax + 1)
    eps_pre = eps[pre_idx]
    sig_pre_nm = sig_nm[pre_idx]
    sig_pre_ev = sig_ev[pre_idx]

    # Young's modulus E from identical small-strain limit (eps = 1% secant slope across all systems)
    pos_mask = eps_pre > 0.0
    ep = eps_pre[pos_mask]
    sp = sig_pre_nm[pos_mask]
    E_nm = float(sp[0] / ep[0])

    # Third-order elastic modulus D: 1-parameter fit sigma = E*eps + D*eps^2 over pre-fracture range
    # (Paper Section 3.3, Eq. 1: E fixed from small strains, D is the sole fitting parameter)
    D_nm = float(np.sum((ep**2) * (sp - E_nm * ep)) / np.sum(ep**4))

    # Also compute 2-parameter quadratic fit (E_quad, D_quad) over full pre-fracture range for sensitivity check
    A = np.column_stack([ep, ep**2])
    E_quad, D_quad = [float(x) for x in np.linalg.lstsq(A, sp, rcond=None)[0]]

    # Cross-check HF stress vs dE/dL on interior pre-fracture points
    if len(pre_idx) >= 4:
        mid = pre_idx[1:-1]
        rel_diff = np.abs(sig_ev[mid] - sig_num_ev[mid]) / np.maximum(np.abs(sig_ev[mid]), 1e-6)
        hf_vs_num_pct = float(np.mean(rel_diff) * 100.0)
    else:
        hf_vs_num_pct = float("nan")

    nu_vals = [p["poisson_ratio"] for p in pts[: imax + 1] if p["poisson_ratio"] is not None]
    nu_first = float(nu_vals[0]) if nu_vals else float("nan")

    return {
        "W0_nm": entry["W0_nm"],
        "W0_ang": entry["W0_ang"],
        "L0_ang": entry["L0_ang"],
        "nat": entry["nat"],
        "E_nm": E_nm,
        "D_nm": D_nm,
        "E_quad_nm": E_quad,
        "D_quad_nm": D_quad,
        "eps_f_pct": eps_f * 100.0,
        "eps_f_grid_pct": eps_f_grid * 100.0,
        "F_f_nm": F_f_nm,
        "F_f_ev": F_f_ev,
        "nu_small": nu_first,
        "imax": imax,
        "hf_vs_dEdL_pct": hf_vs_num_pct,
        "eps_pre_pct": (eps_pre * 100.0).tolist(),
        "sig_pre_ev": sig_pre_ev.tolist(),
        "sig_pre_num_ev": sig_num_ev[pre_idx].tolist(),
        "nu_pre_eps_pct": [p["strain"] * 100.0 for p in pts[1 : imax + 1]],
        "nu_pre": [p["poisson_ratio"] for p in pts[1 : imax + 1]],
    }


def export_csvs(db: Dict, summary: Dict, order: List[str]) -> None:
    bz, ba = summary.get("bulk_zz"), summary.get("bulk_ac")
    with open(OUT_DIR / "elastic_properties_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "system", "type", "N", "nat", "L0_ang", "W0_nm",
            "E_N_per_m", "D_N_per_m", "E_quad_N_per_m", "D_quad_N_per_m",
            "eps_f_pct", "F_f_N_per_m", "F_f_eV_per_A2", "nu_1pct",
            "E_over_Ebulk", "D_over_Dbulk", "Dquad_over_Dbulk",
            "epsf_over_epsfbulk", "Ff_over_Ffbulk", "HF_vs_dEdL_pct",
        ])
        for k in order:
            s = summary[k]
            e = db[k]
            ref = bz if (k.startswith("zgnr") or k == "bulk_zz") else ba
            w.writerow([
                k, e["type"], e.get("N", ""), e["nat"], f"{s['L0_ang']:.5f}", f"{s['W0_nm']:.4f}",
                f"{s['E_nm']:.2f}", f"{s['D_nm']:.2f}", f"{s['E_quad_nm']:.2f}", f"{s['D_quad_nm']:.2f}",
                f"{s['eps_f_pct']:.3f}", f"{s['F_f_nm']:.3f}", f"{s['F_f_ev']:.4f}", f"{s['nu_small']:.4f}",
                f"{s['E_nm']/ref['E_nm']:.4f}" if ref else "",
                f"{s['D_nm']/ref['D_nm']:.4f}" if ref else "",
                f"{s['D_quad_nm']/ref['D_quad_nm']:.4f}" if ref else "",
                f"{s['eps_f_pct']/ref['eps_f_pct']:.4f}" if ref else "",
                f"{s['F_f_nm']/ref['F_f_nm']:.4f}" if ref else "",
                f"{s['hf_vs_dEdL_pct']:.2f}",
            ])

    with open(OUT_DIR / "stress_strain_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "system", "strain_pct", "energy_eV", "L_par_ang", "W_perp_ang",
            "stress_HF_eV_A2", "stress_HF_N_m", "stress_dEdL_eV_A2", "poisson_ratio",
        ])
        for k in order:
            pts = db[k]["points"]
            s_num = compute_numerical_stress(pts, db[k]["W0_ang"])
            for p, sn in zip(pts, s_num):
                w.writerow([
                    k, f"{p['strain']*100:.2f}", f"{p['energy_ev']:.6f}",
                    f"{p['L_par_ang']:.6f}", f"{p['W_perp_ang']:.6f}",
                    f"{p['stress_2d_ev_ang2']:.5f}", f"{p['stress_2d_n_m']:.4f}",
                    f"{sn:.5f}", "" if p["poisson_ratio"] is None else f"{p['poisson_ratio']:.5f}",
                ])


def make_plots(db: Dict, summary: Dict) -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.linewidth": 1.15,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
    })

    z_keys = sorted([k for k in summary if k.startswith("zgnr")], key=lambda k: db[k]["N"])
    a_keys = sorted([k for k in summary if k.startswith("agnr")], key=lambda k: db[k]["N"])

    markers = ["s", "D", "^", "*", "<", "x", "+", "v", "o"]
    colors = ["#d62728", "#2ca02c", "#1f77b4", "#17becf", "#9467bd", "#ff7f0e", "#8c564b"]

    # --- Figure 1 (Paper Figs 2b & 3b): Stress-strain curves ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    ax = axes[0]
    if "bulk_zz" in summary:
        s = summary["bulk_zz"]
        ax.plot(s["eps_pre_pct"], s["sig_pre_ev"], "ko", ms=4.8, label="bulk (DFT)", zorder=10)
    for i, k in enumerate(z_keys):
        s = summary[k]
        N = db[k]["N"]
        ax.plot(
            s["eps_pre_pct"], s["sig_pre_ev"],
            marker=markers[i % len(markers)], color=colors[i % len(colors)],
            mfc="none", lw=1.0, ls="--", ms=5.8,
            label=f"W={s['W0_nm']:.2f} nm, N={N}",
        )
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel(r"Force / length (eV/$\mathrm{\AA}^2$)")
    ax.set_title("(a) ZGNRs — DFT (cf. Fig. 2b)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 3.6)
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="lower right", fontsize=8.8)

    ax = axes[1]
    if "bulk_ac" in summary:
        s = summary["bulk_ac"]
        ax.plot(s["eps_pre_pct"], s["sig_pre_ev"], "ko", ms=4.8, label="bulk (DFT)", zorder=10)
    for i, k in enumerate(a_keys):
        s = summary[k]
        N = db[k]["N"]
        ax.plot(
            s["eps_pre_pct"], s["sig_pre_ev"],
            marker=markers[(i + 1) % len(markers)], color=colors[(i + 1) % len(colors)],
            mfc="none", lw=1.0, ls="--", ms=5.8,
            label=f"W={s['W0_nm']:.2f} nm, N={N}",
        )
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel(r"Force / length (eV/$\mathrm{\AA}^2$)")
    ax.set_title("(b) AGNRs — DFT (cf. Fig. 3b)")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 2.35)
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="lower right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_stress_strain_dft.png", dpi=240)
    plt.close(fig)

    # --- Figure 2 (Paper Figs 4, 5, 6, 7): Normalized elastic properties vs W ---
    if "bulk_zz" in summary and "bulk_ac" in summary:
        bz = summary["bulk_zz"]
        ba = summary["bulk_ac"]
        w_z = [summary[k]["W0_nm"] for k in z_keys]
        w_a = [summary[k]["W0_nm"] for k in a_keys]

        fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.4))
        panels = [
            (
                axes[0, 0],
                [summary[k]["E_nm"] / bz["E_nm"] for k in z_keys],
                [summary[k]["E_nm"] / ba["E_nm"] for k in a_keys],
                r"Normalized Young's Modulus $E / E_{\mathrm{bulk}}$",
                "(a) Young's Modulus (cf. Fig. 4)",
                (0.90, 1.40),
            ),
            (
                axes[0, 1],
                [summary[k]["D_quad_nm"] / bz["D_quad_nm"] for k in z_keys],
                [summary[k]["D_quad_nm"] / ba["D_quad_nm"] for k in a_keys],
                r"Normalized 3rd-order Modulus $D / D_{\mathrm{bulk}}$",
                "(b) Third-Order Elastic Modulus (cf. Fig. 5)",
                (0.85, 1.40),
            ),
            (
                axes[1, 0],
                [summary[k]["eps_f_pct"] / bz["eps_f_pct"] for k in z_keys],
                [summary[k]["eps_f_pct"] / ba["eps_f_pct"] for k in a_keys],
                r"Normalized Fracture Strain $\varepsilon^f / \varepsilon^f_{\mathrm{bulk}}$",
                "(c) Fracture Strain (cf. Fig. 6)",
                (0.80, 1.12),
            ),
            (
                axes[1, 1],
                [summary[k]["F_f_nm"] / bz["F_f_nm"] for k in z_keys],
                [summary[k]["F_f_nm"] / ba["F_f_nm"] for k in a_keys],
                r"Normalized Intrinsic Strength $F^f / F^f_{\mathrm{bulk}}$",
                "(d) Intrinsic Strength (cf. Fig. 7)",
                (0.90, 1.50),
            ),
        ]
        for idx_p, (ax, yz, ya, ylabel, title, ylim) in enumerate(panels):
            ax.axhline(1.0, color="gray", ls=":", lw=1.1)
            if w_z:
                ax.plot(w_z, yz, "rs", ms=6.8, label="ZGNRs — DFT")
            if w_a:
                ax.plot(w_a, ya, "rs", mfc="none", mew=1.4, ms=6.8, label="AGNRs — DFT")
            if idx_p == 1:
                # Also overlay 1-parameter fixed-E D/D_bulk as subtle diamonds
                yz1 = [summary[k]["D_nm"] / bz["D_nm"] for k in z_keys]
                ya1 = [summary[k]["D_nm"] / ba["D_nm"] for k in a_keys]
                ax.plot(w_z, yz1, "bD", ms=4.5, alpha=0.65, label="ZGNRs (1-param fixed E)")
                ax.plot(w_a, ya1, "bD", mfc="none", ms=4.5, alpha=0.65, label="AGNRs (1-param fixed E)")
            ax.set_xlabel("Nanoribbon Width W (nm)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_xlim(0, 3.0)
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.22, ls=":")
            ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_elastic_constants_vs_width.png", dpi=240)
        plt.close(fig)

    # --- Figure 3 (Paper Figs 8b & 9b): Poisson's ratio vs strain ---
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    ax = axes[0]
    if "bulk_zz" in summary:
        s = summary["bulk_zz"]
        ax.plot(s["nu_pre_eps_pct"], s["nu_pre"], "ko", ms=4.8, label="bulk (DFT)", zorder=10)
    for i, k in enumerate(z_keys):
        s = summary[k]
        N = db[k]["N"]
        ax.plot(
            s["nu_pre_eps_pct"], s["nu_pre"],
            marker=markers[i % len(markers)], color=colors[i % len(colors)],
            mfc="none", lw=1.0, ls="--", ms=5.8,
            label=f"W={s['W0_nm']:.2f} nm, N={N}",
        )
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel("Poisson's Ratio")
    ax.set_title("(a) ZGNRs — DFT (cf. Fig. 8b)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 0.40)
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="upper right", fontsize=8.8)

    ax = axes[1]
    if "bulk_ac" in summary:
        s = summary["bulk_ac"]
        ax.plot(s["nu_pre_eps_pct"], s["nu_pre"], "ko", ms=4.8, label="bulk (DFT)", zorder=10)
    for i, k in enumerate(a_keys):
        s = summary[k]
        N = db[k]["N"]
        ax.plot(
            s["nu_pre_eps_pct"], s["nu_pre"],
            marker=markers[(i + 1) % len(markers)], color=colors[(i + 1) % len(colors)],
            mfc="none", lw=1.0, ls="--", ms=5.8,
            label=f"W={s['W0_nm']:.2f} nm, N={N}",
        )
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel("Poisson's Ratio")
    ax.set_title("(b) AGNRs — DFT (cf. Fig. 9b)")
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 0.38)
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_poisson_ratio_dft.png", dpi=240)
    plt.close(fig)

    # --- Figure 4: Validation (HF stress vs dE/dL + spin-polarization diagnostic on 4-ZGNR) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax = axes[0]
    for k, col, lbl in [("bulk_zz", "k", "bulk (zigzag)"), ("zgnr4", "#d62728", "4-ZGNR"), ("agnr7", "#2ca02c", "7-AGNR")]:
        if k not in summary:
            continue
        s = summary[k]
        ax.plot(s["eps_pre_pct"], s["sig_pre_ev"], color=col, lw=1.6, label=f"{lbl} (HF stress)")
        ax.plot(s["eps_pre_pct"], s["sig_pre_num_ev"], "o", color=col, mfc="none", ms=5.5, label=f"{lbl} (dE/dL)")
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel(r"2D Nominal Stress (eV/$\mathrm{\AA}^2$)")
    ax.set_title("(a) Stress Cross-Check: Hellmann-Feynman vs dE/dL")
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="lower right", fontsize=8.2)

    ax = axes[1]
    if "zgnr4" in summary:
        s = summary["zgnr4"]
        ax.plot(s["nu_pre_eps_pct"], s["nu_pre"], "rs-", mfc="none", ms=6.2, lw=1.2, label="4-ZGNR: nspin=1 (replicates Fig. 8b)")
    # Diagnostic nspin=2 points measured in Stage 0 (runs/stage0_spin/z4_s2_eps*.out)
    ax.plot([2.0, 6.0], [0.2691, 0.2487], "b^--", ms=7.2, lw=1.4, label="4-ZGNR: nspin=2 AFM edges (Stage 0)")
    ax.annotate("6% anomaly\n(Fig. 8b peak)", xy=(6.0, 0.3765), xytext=(10.5, 0.365),
                arrowprops=dict(arrowstyle="->", color="#d62728"), color="#d62728", fontsize=9)
    ax.set_xlabel("Strain // (%)")
    ax.set_ylabel("Poisson's Ratio")
    ax.set_title("(b) Spin-Polarization Diagnostic on 4-ZGNR")
    ax.set_xlim(0, 25)
    ax.set_ylim(0.08, 0.41)
    ax.grid(alpha=0.22, ls=":")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_validation_diagnostics.png", dpi=240)
    plt.close(fig)


def main():
    if not RESULTS_JSON.exists():
        print("No results JSON found yet.")
        return
    db = json.loads(RESULTS_JSON.read_text())
    summary = {}
    for k, entry in db.items():
        if len(entry.get("points", [])) >= 3:
            summary[k] = extract_elastic_properties(entry)

    order = (
        [k for k in ["bulk_zz", "bulk_ac"] if k in summary]
        + sorted([k for k in summary if k.startswith("zgnr")], key=lambda k: db[k]["N"])
        + sorted([k for k in summary if k.startswith("agnr")], key=lambda k: db[k]["N"])
    )

    print(f"{'System':8s} | {'W0(nm)':>6s} | {'E(N/m)':>6s} | {'D_1p(N/m)':>9s} | {'D_2p(N/m)':>9s} | {'ef(%)':>6s} | {'Ff(N/m)':>7s} | {'nu(1%)':>6s} | {'HF/dEdL':>7s}")
    print("-" * 92)
    for k in order:
        s = summary[k]
        print(
            f"{k:8s} | {s['W0_nm']:6.3f} | {s['E_nm']:6.1f} | {s['D_nm']:9.1f} | {s['D_quad_nm']:9.1f} | "
            f"{s['eps_f_pct']:6.2f} | {s['F_f_nm']:7.2f} | {s['nu_small']:6.3f} | {s['hf_vs_dEdL_pct']:6.2f}%"
        )

    if "bulk_zz" in summary and "bulk_ac" in summary:
        bz, ba = summary["bulk_zz"], summary["bulk_ac"]
        print("\nNormalized ratios (relative to DFT bulk graphene in same loading direction):")
        print(f"{'System':8s} | {'W0(nm)':>6s} | {'E/E_b':>6s} | {'D1/D1b':>6s} | {'D2/D2b':>6s} | {'ef/efb':>6s} | {'Ff/Ffb':>6s}")
        print("-" * 64)
        for k in order:
            if k.startswith("bulk"):
                continue
            ref = bz if k.startswith("zgnr") else ba
            s = summary[k]
            print(
                f"{k:8s} | {s['W0_nm']:6.3f} | {s['E_nm']/ref['E_nm']:6.3f} | "
                f"{s['D_nm']/ref['D_nm']:6.3f} | {s['D_quad_nm']/ref['D_quad_nm']:6.3f} | "
                f"{s['eps_f_pct']/ref['eps_f_pct']:6.3f} | {s['F_f_nm']/ref['F_f_nm']:6.3f}"
            )

    (OUT_DIR / "elastic_summary.json").write_text(json.dumps(summary, indent=2))
    export_csvs(db, summary, order)
    make_plots(db, summary)
    print(f"\nSaved JSON, CSVs, and 4 publication plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
