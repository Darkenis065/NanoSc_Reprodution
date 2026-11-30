#!/usr/bin/env python3
"""Test cutoff and vacuum convergence for energy difference E(5%)-E(0%), stress, and speed."""
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from gnr_tools import make_zgnr, write_pw_input, parse_pw_output

PWX = "/home/darkenis/Programme/QuantumEspresso/bin/pw.x"
BASE = Path("/home/darkenis/Programme/Nano_Simulation/runs/bench_conv")
BASE.mkdir(parents=True, exist_ok=True)


def run_scf(label, ecutwfc, ecutrho, vac_y, lz, strain=0.0, np_mpi=8, nk=1, tstress=True):
    cell, coords = make_zgnr(4, vac_y=vac_y, lz=lz)
    cell[0, 0] *= (1.0 + strain)
    coords[:, 0] *= (1.0 + strain)
    inp = BASE / f"{label}.in"
    out = BASE / f"{label}.out"
    write_pw_input(
        inp,
        calculation="scf",
        prefix=label,
        outdir=str(BASE / f"tmp_{label}"),
        cell=cell,
        coords=coords,
        kpts=(16, 1, 1),
        ecutwfc=ecutwfc,
        ecutrho=ecutrho,
        degauss=0.005,
        conv_thr=1.0e-7,
        mixing_beta=0.7,
    )
    if not tstress:
        inp.write_text(inp.read_text().replace("tstress = .true.", "tstress = .false."))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = ["mpirun", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
    t0 = time.time()
    with open(out, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    res = parse_pw_output(out)
    sxx = res["stress_kbar"][0, 0] if res["stress_kbar"] is not None else float("nan")
    return res["energy_ev"], sxx, dt


if __name__ == "__main__":
    configs = [
        ("50_500_y15_z15", 50, 500, 15.0, 15.0),
        ("45_420_y15_z12", 45, 420, 15.0, 12.0),
        ("40_360_y15_z12", 40, 360, 15.0, 12.0),
        ("40_320_y15_z10", 40, 320, 15.0, 10.0),
        ("35_300_y15_z10", 35, 300, 15.0, 10.0),
        ("35_280_y12_z10", 35, 280, 12.0, 10.0),
    ]
    print(f"{'config':18s} | {'E(0) eV':>11s} | {'dE(5%) eV':>10s} | {'sxx(5%) kbar':>12s} | {'t(0)+t(5)':>9s}")
    print("-" * 74)
    for name, ew, er, vy, lz in configs:
        e0, s0, t0 = run_scf(f"{name}_s0", ew, er, vy, lz, strain=0.0)
        e5, s5, t5 = run_scf(f"{name}_s5", ew, er, vy, lz, strain=0.05)
        # Convert stress_xx * Ly * Lz -> force in eV/A (independent of vacuum!)
        # 1 kbar = 1/1602.176634 eV/A^3
        cell5, _ = make_zgnr(4, vac_y=vy, lz=lz)
        area_yz = cell5[1, 1] * cell5[2, 2]
        fx5 = -s5 / 1602.176634 * area_yz
        print(f"{name:18s} | {e0:11.5f} | {e5 - e0:10.6f} | {fx5:9.4f} eV/A | {t0+t5:6.1f}s")
