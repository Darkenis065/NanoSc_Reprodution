#!/usr/bin/env python3
"""
Master resumable Quantum ESPRESSO DFT driver for replicating:
Kalosakas, Lathiotakis & Papagelis, Materials 2021, 14, 5042
"Width Dependent Elastic Properties of Graphene Nanoribbons".

Usage:
  python3 run_dft_study.py --targets bulk
  python3 run_dft_study.py --targets zgnr4 zgnr6 zgnr8 agnr7 agnr9 agnr11
  python3 run_dft_study.py --targets all
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from gnr_tools import (
    EV_PER_ANG2_TO_N_PER_M,
    KBAR_TO_EV_PER_ANG3,
    make_agnr,
    make_bulk_graphene,
    make_zgnr,
    parse_pw_output,
    ribbon_width,
    write_pw_input,
)

PWX = "/home/darkenis/Programme/QuantumEspresso/bin/pw.x"
ROOT = Path("/home/darkenis/Programme/Nano_Simulation")
RUNS_DIR = ROOT / "runs" / "prod"
RESULTS_JSON = ROOT / "results" / "dft_data.json"

# Converged DFT parameters (matches C.pbe-rrkjus.UPF suggested min ecutrho=420 Ry)
ECUTWFC = 40.0
ECUTRHO = 420.0
BULK_ECUTWFC = 45.0
BULK_ECUTRHO = 450.0
DEGAUSS = 0.005
VAC_Y = 15.0
LZ = 10.0
CONV_THR = 1.0e-7
FORC_CONV_THR = 8.0e-4
ETOT_CONV_THR = 5.0e-5


def load_db() -> Dict:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {}


def save_db(db: Dict) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=2))
    tmp.replace(RESULTS_JSON)


def run_pw(inp: Path, out: Path, np_mpi: int = 8, nk: int = 1) -> Tuple[int, float]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = ["mpirun", "-np", str(np_mpi), PWX, "-nk", str(nk), "-in", str(inp)]
    for attempt in range(3):
        t0 = time.time()
        with open(out, "w") as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        if proc.returncode == 0:
            return 0, dt
        # Retry transient OpenMPI startup failures
        txt = out.read_text(errors="replace")
        if "MPI_Init_thread" in txt or "prterun" in txt:
            time.sleep(3)
            continue
        return proc.returncode, dt
    return proc.returncode, dt


def is_converged(out: Path) -> Tuple[bool, Optional[Dict]]:
    if not out.exists():
        return False, None
    res = parse_pw_output(out)
    force_ok = (res["total_force"] is None) or (res["total_force"] < 0.005)
    ok = (
        res["job_done"]
        and res["bfgs_converged"]
        and force_ok
        and res["energy_ev"] is not None
        and res["coords_ang"] is not None
        and res["stress_kbar"] is not None
    )
    return ok, res


def run_bulk(db: Dict, np_mpi: int = 8) -> None:
    """Run bulk graphene equilibrium + uniaxial tension along zigzag and armchair directions."""
    bdir = RUNS_DIR / "bulk"
    bdir.mkdir(parents=True, exist_ok=True)

    # 1. Equilibrium 2D vc-relax
    eq_in = bdir / "bulk_eq.in"
    eq_out = bdir / "bulk_eq.out"
    ok, r0 = is_converged(eq_out)
    if not ok:
        cell, coords = make_bulk_graphene(r0=1.422, lz=LZ)
        write_pw_input(
            eq_in,
            calculation="vc-relax",
            prefix="bulk_eq",
            outdir=str(bdir / "tmp"),
            cell=cell,
            coords=coords,
            kpts=(8, 16, 1),
            ecutwfc=BULK_ECUTWFC,
            ecutrho=BULK_ECUTRHO,
            degauss=DEGAUSS,
            cell_dofree="2Dxy",
            conv_thr=1.0e-8,
            forc_conv_thr=3.0e-4,
            etot_conv_thr=1.0e-5,
            mixing_beta=0.7,
        )
        rc, dt = run_pw(eq_in, eq_out, np_mpi=np_mpi, nk=4)
        ok, r0 = is_converged(eq_out)
        print(f"[bulk_eq] rc={rc} ok={ok} wall={dt:.1f}s")
    assert ok and r0 is not None, "bulk_eq failed to converge!"
    c0 = r0["cell_ang"]
    x0 = r0["coords_ang"]
    ax0, ay0 = float(c0[0, 0]), float(c0[1, 1])
    e0 = float(r0["energy_ev"])
    print(f"[bulk_eq] E0={e0:.6f} eV, ax0(AC)={ax0:.5f} A, ay0(ZZ)={ay0:.5f} A, r0={ax0/3:.5f} A")

    # 2. Uniaxial sweeps: zigzag (y) and armchair (x)
    sweeps = [
        (
            "bulk_zz",
            "y",
            "x",
            [0.01, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27],
        ),
        (
            "bulk_ac",
            "x",
            "y",
            [0.01, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.165, 0.175, 0.185, 0.195, 0.205, 0.215],
        ),
    ]

    for name, strain_axis, free_axis, strains in sweeps:
        sdir = RUNS_DIR / name
        sdir.mkdir(parents=True, exist_ok=True)
        si = 0 if strain_axis == "x" else 1
        fi = 1 if strain_axis == "x" else 0
        L0_s = float(c0[si, si])
        L0_f = float(c0[fi, fi])

        points = [
            {
                "strain": 0.0,
                "energy_ev": e0,
                "L_par_ang": L0_s,
                "W_perp_ang": L0_f,
                "force_ev_per_ang": 0.0,
                "stress_2d_ev_ang2": 0.0,
                "stress_2d_n_m": 0.0,
                "poisson_ratio": None,
                "wall_s": 0.0,
            }
        ]
        prev_cell = c0.copy()
        prev_coords = x0.copy()
        prev_eps = 0.0
        max_stress = 0.0
        drops = 0

        for eps in strains:
            tag = f"eps_{int(round(eps * 1000)):04d}"
            inp = sdir / f"{tag}.in"
            out = sdir / f"{tag}.out"
            ok, r = is_converged(out)
            wall = 0.0
            if not ok:
                # Extrapolate cell & coords smoothly
                cell = prev_cell.copy()
                cell[si, si] = L0_s * (1.0 + eps)
                if prev_eps == 0.0:
                    cell[fi, fi] = L0_f * (1.0 - 0.18 * eps)
                else:
                    # keep previous contraction slope
                    d_eps = eps - prev_eps
                    nu_est = -((prev_cell[fi, fi] - L0_f) / L0_f) / prev_eps
                    cell[fi, fi] = max(L0_f * 0.7, prev_cell[fi, fi] - nu_est * d_eps * L0_f)
                # scale atomic coordinates proportionally with cell
                frac = prev_coords @ np.linalg.inv(prev_cell)
                coords = frac @ cell
                write_pw_input(
                    inp,
                    calculation="vc-relax",
                    prefix=f"{name}_{tag}",
                    outdir=str(sdir / "tmp"),
                    cell=cell,
                    coords=coords,
                    kpts=(8, 16, 1),
                    ecutwfc=BULK_ECUTWFC,
                    ecutrho=BULK_ECUTRHO,
                    degauss=DEGAUSS,
                    cell_dofree=free_axis,
                    conv_thr=1.0e-8,
                    forc_conv_thr=4.0e-4,
                    etot_conv_thr=2.0e-5,
                    mixing_beta=0.3 if eps >= 0.12 else 0.7,
                    electron_maxstep=200,
                    nstep=35,
                )
                rc, wall = run_pw(inp, out, np_mpi=np_mpi, nk=4)
                ok, r = is_converged(out)
                if not ok:
                    write_pw_input(
                        inp,
                        calculation="vc-relax",
                        prefix=f"{name}_{tag}",
                        outdir=str(sdir / "tmp"),
                        cell=cell,
                        coords=coords,
                        kpts=(8, 16, 1),
                        ecutwfc=BULK_ECUTWFC,
                        ecutrho=BULK_ECUTRHO,
                        degauss=DEGAUSS,
                        cell_dofree=free_axis,
                        conv_thr=1.0e-8,
                        forc_conv_thr=4.0e-4,
                        etot_conv_thr=2.0e-5,
                        mixing_beta=0.2,
                        electron_maxstep=250,
                        nstep=45,
                    )
                    rc, wall = run_pw(inp, out, np_mpi=np_mpi, nk=4)
                    ok, r = is_converged(out)
                if not ok:
                    print(f"[{name} {tag}] WARNING: failed/unconverged rc={rc}", flush=True)
                    break

            c_fin = r["cell_ang"]
            x_fin = r["coords_ang"]
            L_s = float(c_fin[si, si])
            L_f = float(c_fin[fi, fi])
            s_kbar = float(r["stress_kbar"][si, si])
            # Force along strain axis = -sigma_ss (eV/A^3) * (L_f * Lz)
            force = -s_kbar * KBAR_TO_EV_PER_ANG3 * (L_f * float(c_fin[2, 2]))
            # Nominal 2D stress = Force / original transverse width L0_f
            stress_ev = force / L0_f
            stress_nm = stress_ev * EV_PER_ANG2_TO_N_PER_M
            nu = -((L_f - L0_f) / L0_f) / eps

            pt = {
                "strain": eps,
                "energy_ev": float(r["energy_ev"]),
                "L_par_ang": L_s,
                "W_perp_ang": L_f,
                "force_ev_per_ang": force,
                "stress_2d_ev_ang2": stress_ev,
                "stress_2d_n_m": stress_nm,
                "poisson_ratio": nu,
                "wall_s": wall if wall > 0 else (r["wall_seconds"] or 0.0),
            }
            points.append(pt)
            print(
                f"[{name}] eps={eps*100:5.1f}% E={pt['energy_ev']:10.5f} eV "
                f"sigma={stress_ev:.4f} eV/A^2 ({stress_nm:5.2f} N/m) nu={nu:.4f} wall={pt['wall_s']:.1f}s",
                flush=True,
            )

            prev_cell = c_fin.copy()
            prev_coords = x_fin.copy()
            prev_eps = eps

            db[name] = {
                "type": "bulk",
                "direction": "zigzag" if name == "bulk_zz" else "armchair",
                "L0_ang": L0_s,
                "W0_ang": L0_f,
                "W0_nm": L0_f / 10.0,
                "nat": 4,
                "points": points,
            }
            save_db(db)

            if stress_ev > max_stress:
                max_stress = stress_ev
                drops = 0
            elif eps >= 0.14:
                drops += 1
                if drops >= 2 or stress_ev < 0.96 * max_stress:
                    print(f"[{name}] Passed stress maximum ({max_stress:.4f} eV/A^2); stopping sweep.", flush=True)
                    break


def run_ribbon(db: Dict, family: str, n_layers: int, np_mpi: int = 8) -> None:
    """Run equilibrium vc-relax + fixed-cell strained relaxations for an N-ZGNR or N-AGNR."""
    name = f"{family}{n_layers}"
    rdir = RUNS_DIR / name
    rdir.mkdir(parents=True, exist_ok=True)

    if family == "zgnr":
        cell_init, coords_init = make_zgnr(n_layers, r0=1.421, vac_y=VAC_Y, lz=LZ)
        kpts = (16, 1, 1)
        if n_layers == 4:
            strains = [0.01, 0.02, 0.04, 0.06, 0.08, 0.11, 0.14, 0.17, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26]
        elif n_layers <= 8:
            strains = [0.01, 0.025, 0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26]
        else:
            strains = [0.01, 0.03, 0.07, 0.12, 0.17, 0.205, 0.225, 0.235, 0.245, 0.255]
    elif family == "agnr":
        cell_init, coords_init = make_agnr(n_layers, r0=1.421, vac_y=VAC_Y, lz=LZ)
        kpts = (8, 1, 1)
        if n_layers <= 9:
            strains = [0.01, 0.025, 0.05, 0.08, 0.11, 0.14, 0.16, 0.17, 0.18, 0.19, 0.20, 0.21]
        else:
            strains = [0.01, 0.03, 0.07, 0.11, 0.15, 0.17, 0.18, 0.19, 0.20]
    else:
        raise ValueError(family)

    # 1. Equilibrium vc-relax (cell_dofree='x')
    eq_in = rdir / "eps_0000.in"
    eq_out = rdir / "eps_0000.out"
    ok, r0 = is_converged(eq_out)
    wall0 = 0.0
    if not ok:
        write_pw_input(
            eq_in,
            calculation="vc-relax",
            prefix=f"{name}_0",
            outdir=str(rdir / "tmp"),
            cell=cell_init,
            coords=coords_init,
            kpts=kpts,
            ecutwfc=ECUTWFC,
            ecutrho=ECUTRHO,
            degauss=DEGAUSS,
            cell_dofree="x",
            conv_thr=CONV_THR,
            forc_conv_thr=FORC_CONV_THR,
            etot_conv_thr=ETOT_CONV_THR,
            mixing_beta=0.7,
        )
        rc, wall0 = run_pw(eq_in, eq_out, np_mpi=np_mpi, nk=1)
        ok, r0 = is_converged(eq_out)
        if not ok:
            # Retry with slightly smaller mixing_beta
            write_pw_input(
                eq_in,
                calculation="vc-relax",
                prefix=f"{name}_0",
                outdir=str(rdir / "tmp"),
                cell=cell_init,
                coords=coords_init,
                kpts=kpts,
                ecutwfc=ECUTWFC,
                ecutrho=ECUTRHO,
                degauss=DEGAUSS,
                cell_dofree="x",
                conv_thr=CONV_THR,
                forc_conv_thr=FORC_CONV_THR,
                etot_conv_thr=ETOT_CONV_THR,
                mixing_beta=0.4,
                electron_maxstep=200,
                nstep=120,
            )
            rc, wall0 = run_pw(eq_in, eq_out, np_mpi=np_mpi, nk=1)
            ok, r0 = is_converged(eq_out)
    assert ok and r0 is not None, f"{name} eps=0 failed!"

    c_eq = r0["cell_ang"]
    x_eq = r0["coords_ang"]
    ax0 = float(c_eq[0, 0])
    ly = float(c_eq[1, 1])
    lz = float(c_eq[2, 2])
    w0 = ribbon_width(x_eq)
    e0 = float(r0["energy_ev"])
    print(
        f"\n[{name}] EQ: nat={len(x_eq)} ax0={ax0:.4f} A W0={w0:.4f} A ({w0/10:.3f} nm) "
        f"E0={e0:.5f} eV wall={wall0 or (r0['wall_seconds'] or 0.0):.1f}s",
        flush=True,
    )

    points = [
        {
            "strain": 0.0,
            "energy_ev": e0,
            "L_par_ang": ax0,
            "W_perp_ang": w0,
            "force_ev_per_ang": 0.0,
            "stress_2d_ev_ang2": 0.0,
            "stress_2d_n_m": 0.0,
            "poisson_ratio": None,
            "wall_s": wall0 if wall0 > 0 else (r0["wall_seconds"] or 0.0),
        }
    ]

    prev_x = x_eq.copy()
    prev2_x = None
    prev_eps = 0.0
    prev2_eps = None
    max_stress = 0.0
    drops = 0

    for eps in strains:
        tag = f"eps_{int(round(eps * 1000)):04d}"
        inp = rdir / f"{tag}.in"
        out = rdir / f"{tag}.out"
        cell = c_eq.copy()
        cell[0, 0] = ax0 * (1.0 + eps)

        ok, r = is_converged(out)
        wall = 0.0
        if not ok:
            # Smart coordinate prediction: scale x affinely + extrapolate y
            coords = prev_x.copy()
            coords[:, 0] *= (1.0 + eps) / (1.0 + prev_eps)
            if prev2_x is not None and prev2_eps is not None and (prev_eps - prev2_eps) > 1e-6:
                slope_y = (prev_x[:, 1] - prev2_x[:, 1]) / (prev_eps - prev2_eps)
                # damp extrapolation slightly near fracture
                damp = 0.8 if eps < 0.18 else 0.5
                coords[:, 1] = prev_x[:, 1] + damp * slope_y * (eps - prev_eps)
            else:
                y_mid = 0.5 * (prev_x[:, 1].max() + prev_x[:, 1].min())
                coords[:, 1] = y_mid + (prev_x[:, 1] - y_mid) * (1.0 - 0.22 * (eps - prev_eps))

            write_pw_input(
                inp,
                calculation="relax",
                prefix=f"{name}_{tag}",
                outdir=str(rdir / "tmp"),
                cell=cell,
                coords=coords,
                kpts=kpts,
                ecutwfc=ECUTWFC,
                ecutrho=ECUTRHO,
                degauss=DEGAUSS,
                conv_thr=CONV_THR,
                forc_conv_thr=FORC_CONV_THR,
                etot_conv_thr=ETOT_CONV_THR,
                mixing_beta=0.4 if eps < 0.16 else 0.3,
                electron_maxstep=180,
                nstep=12,
                ion_dynamics="bfgs",
            )
            rc, wall = run_pw(inp, out, np_mpi=np_mpi, nk=1)
            ok, r = is_converged(out)
            if not ok:
                # Fallback to damped dynamics (immune to USPP FFT egg-box BFGS stalls)
                start_coords = r["coords_ang"] if (r is not None and r["coords_ang"] is not None) else coords
                write_pw_input(
                    inp,
                    calculation="relax",
                    prefix=f"{name}_{tag}",
                    outdir=str(rdir / "tmp"),
                    cell=cell,
                    coords=start_coords,
                    kpts=kpts,
                    ecutwfc=ECUTWFC,
                    ecutrho=ECUTRHO,
                    degauss=DEGAUSS,
                    conv_thr=CONV_THR,
                    forc_conv_thr=FORC_CONV_THR,
                    etot_conv_thr=ETOT_CONV_THR,
                    mixing_beta=0.3,
                    electron_maxstep=220,
                    nstep=35,
                    ion_dynamics="damp",
                )
                rc, wall = run_pw(inp, out, np_mpi=np_mpi, nk=1)
                ok, r = is_converged(out)
                if not ok:
                    print(f"[{name} {tag}] WARNING: unconverged (likely fractured) rc={rc}", flush=True)
                    break

        x_fin = r["coords_ang"]
        w = ribbon_width(x_fin)
        sxx_kbar = float(r["stress_kbar"][0, 0])
        force_x = -sxx_kbar * KBAR_TO_EV_PER_ANG3 * (ly * lz)
        stress_ev = force_x / w0
        stress_nm = stress_ev * EV_PER_ANG2_TO_N_PER_M
        nu = -((w - w0) / w0) / eps

        pt = {
            "strain": eps,
            "energy_ev": float(r["energy_ev"]),
            "L_par_ang": float(cell[0, 0]),
            "W_perp_ang": w,
            "force_ev_per_ang": force_x,
            "stress_2d_ev_ang2": stress_ev,
            "stress_2d_n_m": stress_nm,
            "poisson_ratio": nu,
            "wall_s": wall if wall > 0 else (r["wall_seconds"] or 0.0),
        }
        points.append(pt)
        print(
            f"[{name}] eps={eps*100:5.1f}% E={pt['energy_ev']:11.5f} eV "
            f"W={w:.4f} A sigma={stress_ev:.4f} eV/A^2 ({stress_nm:5.2f} N/m) nu={nu:.4f} wall={pt['wall_s']:.1f}s",
            flush=True,
        )

        prev2_x = prev_x
        prev2_eps = prev_eps
        prev_x = x_fin.copy()
        prev_eps = eps

        db[name] = {
            "type": family,
            "N": n_layers,
            "L0_ang": ax0,
            "W0_ang": w0,
            "W0_nm": w0 / 10.0,
            "nat": len(x_fin),
            "points": points,
        }
        save_db(db)

        if stress_ev > max_stress:
            max_stress = stress_ev
            drops = 0
        elif eps >= 0.155:
            drops += 1
            if drops >= 1:
                print(f"[{name}] Passed stress maximum ({max_stress:.4f} eV/A^2); stopping sweep.", flush=True)
                break


ALL_TARGETS = [
    "bulk",
    "zgnr4", "zgnr6", "zgnr8", "zgnr10", "zgnr12", "zgnr20", "zgnr25",
    "agnr7", "agnr9", "agnr11", "agnr13", "agnr17", "agnr19",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["bulk"])
    ap.add_argument("--np", type=int, default=8)
    args = ap.parse_args()

    targets = ALL_TARGETS if "all" in args.targets else args.targets
    db = load_db()

    for t in targets:
        if t == "bulk":
            run_bulk(db, np_mpi=args.np)
        elif t.startswith("zgnr"):
            run_ribbon(db, "zgnr", int(t[4:]), np_mpi=args.np)
        elif t.startswith("agnr"):
            run_ribbon(db, "agnr", int(t[4:]), np_mpi=args.np)
        else:
            raise ValueError(f"Unknown target: {t}")


if __name__ == "__main__":
    main()
