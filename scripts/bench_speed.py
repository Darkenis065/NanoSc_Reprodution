#!/usr/bin/env python3
"""Benchmark MPI/OMP/nk parallelization and cutoff convergence on bulk graphene and 4-ZGNR."""
import os
import subprocess
import time
from pathlib import Path
from gnr_tools import make_zgnr, write_pw_input, parse_pw_output

PWX = "/home/darkenis/Programme/QuantumEspresso/bin/pw.x"
BASE = Path("/home/darkenis/Programme/Nano_Simulation/runs/bench_speed")
BASE.mkdir(parents=True, exist_ok=True)


def run_case(label, ecutwfc, ecutrho, lz, np_mpi, nk, omp):
    cell, coords = make_zgnr(4, lz=lz)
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
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp)
    env["OPENBLAS_NUM_THREADS"] = "1"
    cmd = ["mpirun", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
    t0 = time.time()
    with open(out, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    res = parse_pw_output(out)
    # get stress xx
    sxx = res["stress_kbar"][0, 0] if res["stress_kbar"] is not None else float("nan")
    # get RAM line
    ram = ""
    for line in out.read_text().splitlines():
        if "Estimated total dynamical RAM" in line:
            ram = line.strip()
    print(f"{label:22s}: wall={dt:5.1f}s E={res['energy_ev']:12.5f} eV sxx={sxx:7.2f} kbar | {ram}")


if __name__ == "__main__":
    # 1. Parallelism comparison at 50/500, lz=15
    run_case("p_np8_nk1_o1", 50, 500, 15.0, 8, 1, 1)
    run_case("p_np8_nk2_o1", 50, 500, 15.0, 8, 2, 1)
    run_case("p_np4_nk1_o2", 50, 500, 15.0, 4, 1, 2)
    run_case("p_np4_nk2_o2", 50, 500, 15.0, 4, 2, 2)
    # 2. Cutoff & lz convergence at best parallel config (np8_nk2_o1)
    run_case("c_50_420_lz15", 50, 420, 15.0, 8, 2, 1)
    run_case("c_40_400_lz15", 40, 400, 15.0, 8, 2, 1)
    run_case("c_40_320_lz15", 40, 320, 15.0, 8, 2, 1)
    run_case("c_35_320_lz12", 35, 320, 12.0, 8, 2, 1)
    run_case("c_40_360_lz12", 40, 360, 12.0, 8, 2, 1)
    run_case("c_50_500_lz12", 50, 500, 12.0, 8, 2, 1)
