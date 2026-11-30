#!/usr/bin/env python3
"""
Stage 0: Compare nspin=1 vs nspin=2 (AFM edges) for 4-ZGNR at strain = 0%, 2%, 6%
to determine which spin treatment matches Kalosakas et al. (Materials 2021, 14, 5042)
(specifically W0 = 0.70 nm, E/E_bulk ~ 1.35, and nu(6%) ~ 0.34).
"""
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from gnr_tools import make_zgnr, write_pw_input, parse_pw_output, ribbon_width, EV_PER_ANG2_TO_N_PER_M

PWX = "/home/darkenis/Programme/QuantumEspresso/bin/pw.x"
BASE = Path("/home/darkenis/Programme/Nano_Simulation/runs/stage0_spin")
BASE.mkdir(parents=True, exist_ok=True)


def run_pw(inp: Path, out: Path, np_mpi: int = 8, nk: int = 1):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = ["mpirun", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
    t0 = time.time()
    with open(out, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.time() - t0


def run_mode(nspin: int):
    tag = f"z4_s{nspin}"
    cell0, coords0 = make_zgnr(4, vac_y=15.0, lz=10.0)
    sp = None
    smag = None
    if nspin == 2:
        sp = ["C"] * len(coords0)
        ymin, ymax = coords0[:, 1].min(), coords0[:, 1].max()
        for i, p in enumerate(coords0):
            if abs(p[1] - ymin) < 1e-3:
                sp[i] = "C1"
            elif abs(p[1] - ymax) < 1e-3:
                sp[i] = "C2"
        smag = {"C1": 0.5, "C2": -0.5, "C": 0.0}

    # 1. vc-relax at eps=0
    inp0 = BASE / f"{tag}_eps00.in"
    out0 = BASE / f"{tag}_eps00.out"
    write_pw_input(
        inp0,
        calculation="vc-relax",
        prefix=f"{tag}_0",
        outdir=str(BASE / f"tmp_{tag}"),
        cell=cell0,
        coords=coords0,
        kpts=(16, 1, 1),
        ecutwfc=40.0,
        ecutrho=320.0,
        degauss=0.005,
        nspin=nspin,
        cell_dofree="x",
        conv_thr=1.0e-7,
        forc_conv_thr=3.0e-4,
        etot_conv_thr=1.0e-5,
        mixing_beta=0.5 if nspin == 2 else 0.7,
        species_labels=sp,
        starting_magnetization=smag,
    )
    rc, dt0 = run_pw(inp0, out0)
    r0 = parse_pw_output(out0)
    c_eq = r0["cell_ang"]
    x_eq = r0["coords_ang"]
    ax0 = c_eq[0, 0]
    w0 = ribbon_width(x_eq)
    print(f"\n=== {tag} (nspin={nspin}) ===")
    print(f"eps=0.00: rc={rc} done={r0['job_done']} bfgs={r0['bfgs_converged']} wall={dt0:.1f}s "
          f"E={r0['energy_ev']:.6f} eV ax0={ax0:.4f} A W0={w0:.4f} A ({w0/10:.3f} nm) "
          f"mag={r0['total_mag']}/{r0['abs_mag']}")

    prev_x = x_eq.copy()
    prev_eps = 0.0
    results = [(0.0, r0["energy_ev"], ax0, w0, 0.0)]
    for eps in [0.02, 0.06]:
        cell = c_eq.copy()
        cell[0, 0] = ax0 * (1.0 + eps)
        coords = prev_x.copy()
        coords[:, 0] *= (1.0 + eps) / (1.0 + prev_eps)
        inp = BASE / f"{tag}_eps{int(round(eps*100)):02d}.in"
        out = BASE / f"{tag}_eps{int(round(eps*100)):02d}.out"
        write_pw_input(
            inp,
            calculation="relax",
            prefix=f"{tag}_{int(round(eps*100))}",
            outdir=str(BASE / f"tmp_{tag}"),
            cell=cell,
            coords=coords,
            kpts=(16, 1, 1),
            ecutwfc=40.0,
            ecutrho=320.0,
            degauss=0.005,
            nspin=nspin,
            conv_thr=1.0e-7,
            forc_conv_thr=3.0e-4,
            etot_conv_thr=1.0e-5,
            mixing_beta=0.5 if nspin == 2 else 0.7,
            species_labels=sp,
            starting_magnetization=smag,
        )
        rc, dt = run_pw(inp, out)
        r = parse_pw_output(out)
        w = ribbon_width(r["coords_ang"])
        nu = -((w - w0) / w0) / eps
        # 2D stress from stress tensor: sigma_2d = -s_xx (eV/A^3) * Ly * Lz / W0
        sxx_kbar = r["stress_kbar"][0, 0]
        force_x = -sxx_kbar / 1602.176634 * (cell[1, 1] * cell[2, 2])
        sigma_2d = force_x / w0  # eV/A^2
        print(f"eps={eps:.2f}: rc={rc} done={r['job_done']} bfgs={r['bfgs_converged']} wall={dt:.1f}s "
              f"E={r['energy_ev']:.6f} eV W={w:.4f} A nu={nu:.4f} "
              f"sigma_2d={sigma_2d:.4f} eV/A^2 (E_sec={sigma_2d/eps*EV_PER_ANG2_TO_N_PER_M:.1f} N/m) "
              f"mag={r['total_mag']}/{r['abs_mag']}")
        prev_x = r["coords_ang"].copy()
        prev_eps = eps
        results.append((eps, r["energy_ev"], cell[0, 0], w, sigma_2d))


if __name__ == "__main__":
    run_mode(1)
    run_mode(2)
