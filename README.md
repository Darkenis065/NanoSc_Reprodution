# Width Dependent Elastic Properties of Graphene Nanoribbons — DFT Reproduction

A complete, reproducible first-principles Density Functional Theory (DFT) replication of **Kalosakas, Lathiotakis & Papagelis, *Materials* 2021, 14, 5042** (*"Width Dependent Elastic Properties of Graphene Nanoribbons"*) carried out with **Quantum ESPRESSO v7.5**.

- **Authors:** Jose Luis Zamora Alvarado & Eric Jesus Arciniegas Barreto
- **Methodology Note:** A Gemini AI agent was used to perform the end-to-end replication workflow — bibliography forensics, pseudopotential reconstruction, geometry/benchmark scripting, automated Quantum ESPRESSO sweeps, numerical debugging, post-processing, and drafting of the accompanying article report and presentation.

---

## Overview

This repository reproduces the uniaxial tensile DFT simulations up to fracture across **11 periodic carbon systems** with unpassivated edges:

- **Bulk graphene (2 orientations):** zigzag (`bulk_zz`) and armchair (`bulk_ac`)
- **Zigzag graphene nanoribbons (5 ZGNRs):** $N = 4, 6, 8, 10, 12$ ($W_0 = 0.70\text{--}2.41\,\text{nm}$)
- **Armchair graphene nanoribbons (4 AGNRs):** $N = 7, 9, 11, 13$ ($W_0 = 0.71\text{--}1.45\,\text{nm}$)

For each system, the workflow extracts all five elastic observables studied in the original article:
1. Equilibrium ribbon width $W_0$ and periodic repeat length $L_0$ (`vc-relax`)
2. 2D Young's modulus $E$ (small-strain limit)
3. Third-order nonlinear elastic modulus $D$ ($\sigma = E\varepsilon + D\varepsilon^2$)
4. Fracture strain $\varepsilon^f$ and intrinsic strength $F^f$
5. Strain-dependent Poisson's ratio $\nu(\varepsilon)$

---

## Visual Summary of Results

| Uniaxial Stress–Strain Curves (ZGNRs & AGNRs) | Normalized Elastic Constants vs. Width |
| :---: | :---: |
| ![Stress-Strain DFT](results/fig_stress_strain_dft.png) | ![Elastic Constants vs Width](results/fig_elastic_constants_vs_width.png) |

| Poisson's Ratio vs. Axial Strain | Stress & Spin-Polarization Validation |
| :---: | :---: |
| ![Poisson Ratio DFT](results/fig_poisson_ratio_dft.png) | ![Validation Diagnostics](results/fig_validation_diagnostics.png) |

---

## Quantitative Summary

| System | $N_{\text{at}}$ | $W_0$ (nm) | $W_0^{\text{ref}}$ (nm) | $E$ (N/m) | $E/E_b$ | $D_{2\text{p}}/D_b$ | $\varepsilon^f$ (%) | $F^f$ (N/m) | $F^f/F^f_b$ | $\nu(1\%)$ | HF vs. $dE/dL$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bulk_zz` | 4 | 0.426 | — | 338.2 | 1.000 | 1.000 | 22.89 | 37.34 | 1.000 | 0.161 | 1.12% |
| `bulk_ac` | 4 | 0.246 | — | 336.6 | 1.000 | 1.000 | 19.29 | 34.20 | 1.000 | 0.162 | 1.11% |
| `zgnr4` | 8 | 0.700 | 0.70 | 443.4 | 1.311 | 1.300 | 22.42 | 53.53 | 1.434 | 0.318 | 1.24% |
| `zgnr6` | 12 | 1.126 | 1.13 | 410.8 | 1.215 | 1.230 | 23.30 | 47.48 | 1.272 | 0.270 | 1.27% |
| `zgnr8` | 16 | 1.554 | 1.55 | 388.3 | 1.148 | 1.160 | 22.69 | 44.74 | 1.198 | 0.256 | 1.22% |
| `zgnr10` | 20 | 1.981 | 1.98 | 376.1 | 1.112 | 1.126 | 22.92 | 43.08 | 1.154 | 0.248 | 2.06% |
| `zgnr12` | 24 | 2.407 | 2.41 | 364.2 | 1.077 | 1.095 | 23.08 | 42.12 | 1.128 | 0.248 | 1.77% |
| `agnr7` | 14 | 0.713 | 0.72 | 335.6 | 0.997 | 1.026 | 16.28 | 33.47 | 0.979 | 0.316 | 2.04% |
| `agnr9` | 18 | 0.958 | 0.96 | 334.1 | 0.993 | 1.032 | 17.18 | 33.76 | 0.987 | 0.293 | 1.71% |
| `agnr11` | 22 | 1.207 | 1.21 | 332.3 | 0.987 | 0.991 | 17.63 | 33.57 | 0.982 | 0.277 | 2.59% |
| `agnr13` | 26 | 1.453 | 1.46 | 336.9 | 1.001 | 1.028 | 17.91 | 33.60 | 0.983 | 0.275 | 2.05% |

**Key Highlights:**
- **ZGNRs:** Narrow unpassivated zigzag ribbons stiffen strongly ($E/E_b = 1.311$, $F^f/F^f_b = 1.434$ at $W_0 = 0.70\,\text{nm}$, matching the paper's $\approx 1.44$), while fracture strain remains within $\pm 2\%$ of bulk graphene.
- **AGNRs:** Unpassivated armchair ribbons preserve bulk stiffness and strength ($E/E_b \approx 0.99\text{--}1.00$, $F^f/F^f_b \approx 0.98$), while fracturing earlier ($\varepsilon^f/\varepsilon^f_b = 0.844 \to 0.928$).
- **Poisson's Ratio & Spin Diagnostic:** Narrower ribbons of both chiralities exhibit elevated $\nu(\varepsilon)$ compared to bulk (`0.161`). The non-monotonic `4-ZGNR` peak at $\varepsilon_\parallel = 6\%$ ($\nu = 0.376$, cf. Fig. 8b of Kalosakas *et al.*) is faithfully reproduced under `nspin = 1` and suppressed under antiferromagnetic-edge `nspin = 2` ($\nu = 0.249$).

---

## Repository Structure

```text
.
├── pseudo/                     # Reconstructed GGA-PBE ultrasoft carbon pseudopotential
│   ├── C.pbe-rrkjus.in         #   ld1.x atomic input
│   └── C.pbe-rrkjus.UPF        #   Generated RRKJ ultrasoft pseudopotential (Zval = 4)
├── scripts/                    # Python automation, benchmarking, and analysis stack
│   ├── gnr_tools.py            #   Periodic ZGNR/AGNR/bulk builders, QE input writer & parser
│   ├── run_dft_study.py        #   Resumable DFT strain-sweep driver with fallbacks & checkpointing
│   ├── analyze_and_plot.py     #   Elastic-constant fitting, HF vs dE/dL validation, CSV & plots
│   ├── make_bench.py           #   Initial geometry & single-point benchmark generator
│   ├── run_bench.py            #   Benchmark runner wrapper
│   ├── bench_speed.py          #   MPI/OpenMP & -nk memory-scaling benchmark
│   ├── bench_conv.py           #   Plane-wave cutoff and vacuum-padding convergence tests
│   ├── test_spin_z4.py         #   4-ZGNR nspin=1 vs nspin=2 AFM-edge diagnostic
│   └── make_geometry_fig.py    #   Atomistic GNR geometry figure generator for the report
├── results/                    # Aggregated DFT datasets, CSV tables, and publication plots
│   ├── dft_data.json           #   Full raw checkpoint database for all 11 systems
│   ├── elastic_summary.json    #   Extracted elastic moduli, fracture points, and Poisson curves
│   ├── elastic_properties_summary.csv
│   ├── stress_strain_curves.csv
│   └── fig_*.png               #   Publication-quality replication figures
├── runs/                       # Raw Quantum ESPRESSO inputs/outputs (benchmarks & production)
├── Report/                     # 27-page article-style reproduction report (Rho LaTeX class)
│   ├── main.tex                #   Full manuscript + full script appendices
│   ├── main.pdf                #   Compiled PDF report
│   └── rho.bib                 #   BibLaTeX bibliography
└── Presentation/               # 18-slide retro monochrome Beamer deck (Terminal theme)
    ├── main.tex                #   2-block presentation with TikZ diagrams & result slides
    ├── main.pdf                #   Compiled 16:9 Beamer presentation
    ├── beamerthemeterminal.sty #   Terminal Beamer theme
    ├── make_terminal_plots.py  #   Monochrome Terminal-style plot generator
    └── figures/                #   Monochrome presentation figures
```

---

## DFT Methodology & Key Engineering Findings

| Parameter | Production Value | Notes |
| :--- | :--- | :--- |
| Code | Quantum ESPRESSO v7.5 (`pw.x`, `ld1.x`) | MPI parallelized (`OMP_NUM_THREADS=1`) |
| XC Functional | GGA-PBE | Scalar-relativistic |
| Pseudopotential | `C.pbe-rrkjus.UPF` | Generated via `ld1.x` from `C.pbe-rrkjus.in` |
| Cutoffs (`ecutwfc` / `ecutrho`) | `40 / 420 Ry` (GNRs), `45 / 450 Ry` (bulk) | Satisfies USPP `420 Ry` charge-density minimum; eliminates aliasing |
| Smearing | Marzari–Vanderbilt (`mv`), `0.005 Ry` | Metallic/narrow-gap edge stability |
| $k$-point Grid | `16x1x1` (ZGNRs), `8x1x1` (AGNRs), `8x16x1` (bulk) | Monkhorst–Pack, periodic along $x$ |
| Vacuum Padding | $15\,\text{\AA}$ lateral ($y$), $10\,\text{\AA}$ out-of-plane ($z$) | $3.7\times$ speedup vs. `50/500 Ry, 15 Å` at `0.25%` force diff |
| Parallelism | `mpirun -np 8 pw.x -nk 1` (GNRs) | Eliminated `-nk 8` RAM blow-up (`4.64 GB` $\to$ `1.80 GB`, $\sim 2\times$ faster) |
| Spin Polarization | `nspin = 1` | Validated via `4-ZGNR` $6\%$ Poisson peak diagnostic |

---

## Reproducing the Project

### Prerequisites
- **Quantum ESPRESSO** (`pw.x`, `ld1.x`, OpenMPI `mpirun`) — update `PWX` in `scripts/run_dft_study.py` if your QE installation path differs.
- **Python 3** with `numpy` and `matplotlib`.
- **TeX Live** (`pdflatex` + `biber` + `minted`/Pygments for `Report/`; `xelatex` for `Presentation/`).

### 1. Reconstruct the Pseudopotential (optional — already included in `pseudo/`)
```bash
cd pseudo
ld1.x < C.pbe-rrkjus.in > ld1.out
```

### 2. Run DFT Simulations
`run_dft_study.py` is fully resumable and checkpoints every converged strain point into `results/dft_data.json`:
```bash
# Run bulk graphene references
python3 scripts/run_dft_study.py --targets bulk

# Run specific nanoribbons or all 11 systems
python3 scripts/run_dft_study.py --targets zgnr4 zgnr6 agnr7
python3 scripts/run_dft_study.py --targets all
```

### 3. Re-Run Post-Processing & Figures
```bash
python3 scripts/analyze_and_plot.py
```

### 4. Compile the Report (`Report/main.pdf`)
```bash
cd Report
pdflatex -shell-escape -interaction=nonstopmode main.tex
biber main
pdflatex -shell-escape -interaction=nonstopmode main.tex
pdflatex -shell-escape -interaction=nonstopmode main.tex
```

### 5. Compile the Presentation (`Presentation/main.pdf`)
```bash
cd Presentation
python3 make_terminal_plots.py
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

---

## Primary Reference

- G. Kalosakas, N. N. Lathiotakis, and K. Papagelis, *"Width Dependent Elastic Properties of Graphene Nanoribbons,"* **Materials**, vol. 14, no. 17, 5042 (2021). DOI: `10.3390/ma14175042`
- Companion methodology references: G. Kalosakas *et al.*, *J. Appl. Phys.* **113**, 134307 (2013); Z. G. Fthenakis & N. N. Lathiotakis, *Phys. Chem. Chem. Phys.* **17**, 16418 (2015).
