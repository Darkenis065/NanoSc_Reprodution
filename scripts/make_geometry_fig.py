#!/usr/bin/env python3
"""Generate Figure 1 schematic of ZGNR (N=5) and AGNR (N=7) DFT unit cells from gnr_tools."""
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from gnr_tools import make_zgnr, make_agnr

OUT = Path("/home/darkenis/Programme/Nano_Simulation/Report/figures/fig_gnr_geometry.png")


def draw_ribbon(ax, cell, coords, n_rep, title, n_layers, is_zgnr):
    ax_len = cell[0, 0]
    pts = []
    for r in range(n_rep):
        shifted = coords.copy()
        shifted[:, 0] += r * ax_len
        pts.append(shifted)
    all_pts = np.vstack(pts)
    # Shift y so min is 0
    y0 = all_pts[:, 1].min()
    all_pts[:, 1] -= y0
    ymax = all_pts[:, 1].max()

    # Draw C-C bonds (distance < 1.65 A)
    for i in range(len(all_pts)):
        for j in range(i + 1, len(all_pts)):
            d = np.linalg.norm(all_pts[i, :2] - all_pts[j, :2])
            if 0.5 < d < 1.65:
                ax.plot([all_pts[i, 0], all_pts[j, 0]], [all_pts[i, 1], all_pts[j, 1]],
                        color="#333333", lw=1.4, zorder=1)

    # Highlight unit cell (middle repeat)
    r_mid = n_rep // 2
    x_start = r_mid * ax_len - 0.15
    rect = Rectangle((x_start, -0.65), ax_len, ymax + 1.30,
                     linewidth=1.8, edgecolor="#c62828", facecolor="#c62828", alpha=0.07, zorder=0)
    ax.add_patch(rect)
    rect_b = Rectangle((x_start, -0.65), ax_len, ymax + 1.30,
                       linewidth=1.8, edgecolor="#c62828", facecolor="none", zorder=3)
    ax.add_patch(rect_b)

    # Draw atoms
    ax.scatter(all_pts[:, 0], all_pts[:, 1], s=32, color="#1b3a28", edgecolor="white", linewidth=0.4, zorder=4)

    # Layer numbering N on the right
    x_right = all_pts[:, 0].max() + 0.9
    if is_zgnr:
        for k in range(n_layers):
            yk = k * 1.5 * 1.422 + 0.25 * 1.422
            ax.plot([x_right - 0.35, x_right + 0.1], [yk, yk], color="#1b5e20", lw=0.9)
            ax.text(x_right + 0.25, yk, f"{n_layers - k}", va="center", ha="left", fontsize=8.5, color="#1b5e20")
    else:
        dy = 0.5 * np.sqrt(3.0) * 1.422
        for k in range(n_layers):
            yk = k * dy
            ax.plot([x_right - 0.35, x_right + 0.1], [yk, yk], color="#1b5e20", lw=0.9)
            ax.text(x_right + 0.25, yk, f"{n_layers - k}", va="center", ha="left", fontsize=8.5, color="#1b5e20")
    ax.text(x_right + 0.35, ymax + 1.05, "N", va="bottom", ha="center", fontsize=9.5, fontweight="bold", color="#1b5e20")

    # Width arrow W on the left
    x_left = all_pts[:, 0].min() - 1.1
    ax.annotate("", xy=(x_left, ymax), xytext=(x_left, 0.0),
                arrowprops=dict(arrowstyle="<->", color="#1b5e20", lw=1.3))
    ax.text(x_left - 0.45, 0.5 * ymax, "W", va="center", ha="right", fontsize=10, fontweight="bold", color="#1b5e20")

    # Periodic length arrow ax at top of unit cell
    ax.annotate("", xy=(x_start + ax_len, ymax + 1.15), xytext=(x_start, ymax + 1.15),
                arrowprops=dict(arrowstyle="<->", color="#c62828", lw=1.3))
    ax.text(x_start + 0.5 * ax_len, ymax + 1.45,
            rf"$a_x \approx {ax_len:.2f}\,\mathrm{{\AA}}$", va="bottom", ha="center", fontsize=9, color="#c62828")
    ax.text(x_start + 0.5 * ax_len, -1.15, "DFT Unit Cell", va="top", ha="center", fontsize=8.8, color="#c62828", fontweight="bold")

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_aspect("equal")
    ax.set_xlim(x_left - 1.5, x_right + 1.4)
    ax.set_ylim(-2.1, ymax + 2.7)
    ax.axis("off")


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    cell_z, coords_z = make_zgnr(5, r0=1.422)
    cell_a, coords_a = make_agnr(7, r0=1.422)
    draw_ribbon(axes[0], cell_z, coords_z, n_rep=7, title="(a) 5-ZGNR (Zigzag Edge, 2N atoms/cell)", n_layers=5, is_zgnr=True)
    draw_ribbon(axes[1], cell_a, coords_a, n_rep=4, title="(b) 7-AGNR (Armchair Edge, 2N atoms/cell)", n_layers=7, is_zgnr=False)
    fig.tight_layout()
    fig.savefig(OUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
