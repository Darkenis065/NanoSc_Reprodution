#!/usr/bin/env python3
"""Run benchmark vc-relax calculations and summarize timing, geometry, and energetics."""
import os
import subprocess
import time
from pathlib import Path
from gnr_tools import parse_pw_output, ribbon_width

PWX = "/home/darkenis/Programme/QuantumEspresso/bin/pw.x"
BASE = Path("/home/darkenis/Programme/Nano_Simulation/runs/bench")


def run_pw(inp: Path, out: Path, np_mpi: int = 8, nk: int = 4, omp: int = 1):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = ["mpirun", "--bind-to", "core", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
    t0 = time.time()
    with open(out, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        # fallback without --bind-to core if needed
        cmd = ["mpirun", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
        t0 = time.time()
        with open(out, "w") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
    return proc.returncode, dt


if __name__ == "__main__":
    jobs = [
        ("bulk_vcrelax", 8, 8, 1),
        ("zgnr4_nspin1", 8, 8, 1),
        ("zgnr4_nspin2", 8, 8, 1),
        ("agnr7_nspin1", 8, 4, 1),
    ]
    for name, np_mpi, nk, omp in jobs:
        inp = BASE / f"{name}.in"
        out = BASE / f"{name}.out"
        rc, dt = run_pw(inp, out, np_mpi=np_mpi, nk=nk, omp=omp)
        res = parse_pw_output(out)
        w = ribbon_width(res["coords_ang"]) / 10.0 if res["coords_ang"] is not None else None
        ax = res["cell_ang"][0, 0] if res["cell_ang"] is not None else None
        ay = res["cell_ang"][1, 1] if res["cell_ang"] is not None else None
        print(
            f"{name:14s}: rc={rc} done={res['job_done']} bfgs={res['bfgs_converged']} "
            f"wall={dt:6.1f}s E={res['energy_ev']:.5f} eV ax={ax:.4f} A ay={ay:.4f} A "
            f"W={w:.4f} nm mag={res['total_mag']}/{res['abs_mag']}"
            if res["energy_ev"] is not None and ax is not None
            else f"{name:14s}: rc={rc} FAILED wall={dt:.1f}s"
        )
