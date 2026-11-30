#!/usr/bin/env python3
"""
Geometry generation, Quantum ESPRESSO input creation, and output parsing utilities
for replicating Kalosakas, Lathiotakis & Papagelis (Materials 2021, 14, 5042):
"Width Dependent Elastic Properties of Graphene Nanoribbons".
"""

import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Physical constants
RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903
EV_PER_ANG2_TO_N_PER_M = 16.02176634  # 1 eV/A^2 = 16.02176634 N/m
KBAR_TO_EV_PER_ANG3 = 1.0 / 1602.176634  # 1 eV/A^3 = 1602.176634 kbar

PSEUDO_DIR = "/home/darkenis/Programme/Nano_Simulation/pseudo"
PSEUDO_FILE = "C.pbe-rrkjus.UPF"
C_MASS = 12.0107


def make_bulk_graphene(r0: float = 1.422, lz: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    4-atom rectangular unit cell of bulk graphene.
    x: armchair direction (ax = 3 * r0)
    y: zigzag direction   (ay = sqrt(3) * r0)
    z: vacuum             (lz)
    Returns (cell_ang [3x3], coords_ang [4x3]).
    """
    ax = 3.0 * r0
    ay = math.sqrt(3.0) * r0
    cell = np.diag([ax, ay, lz])
    frac = np.array([
        [0.0,       0.0, 0.5],
        [1.0 / 3.0, 0.0, 0.5],
        [0.5,       0.5, 0.5],
        [5.0 / 6.0, 0.5, 0.5],
    ])
    coords = frac @ cell
    return cell, coords


def make_zgnr(n_chains: int, r0: float = 1.422, vac_y: float = 16.0, lz: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unpassivated N-ZGNR (N zigzag chains, 2*N carbon atoms per unit cell).
    Periodic along x (ax = sqrt(3) * r0), width along y, vacuum along y & z.
    """
    ax = math.sqrt(3.0) * r0
    coords_list = []
    for k in range(n_chains):
        y0 = k * 1.5 * r0
        y1 = y0 + 0.5 * r0
        if k % 2 == 0:
            coords_list.append([0.0, y0, lz / 2.0])
            coords_list.append([0.5 * ax, y1, lz / 2.0])
        else:
            coords_list.append([0.5 * ax, y0, lz / 2.0])
            coords_list.append([0.0, y1, lz / 2.0])
    coords = np.array(coords_list, dtype=float)
    width = coords[:, 1].max() - coords[:, 1].min()
    ly = width + vac_y
    # Center ribbon along y
    coords[:, 1] += 0.5 * (ly - width) - coords[:, 1].min()
    cell = np.diag([ax, ly, lz])
    return cell, coords


def make_agnr(n_dimers: int, r0: float = 1.422, vac_y: float = 16.0, lz: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unpassivated N-AGNR (N dimer lines, 2*N carbon atoms per unit cell).
    Periodic along x (ax = 3 * r0), width along y, vacuum along y & z.
    """
    ax = 3.0 * r0
    dy = 0.5 * math.sqrt(3.0) * r0
    coords_list = []
    for k in range(n_dimers):
        yk = k * dy
        if k % 2 == 0:
            coords_list.append([0.0, yk, lz / 2.0])
            coords_list.append([r0, yk, lz / 2.0])
        else:
            coords_list.append([1.5 * r0, yk, lz / 2.0])
            coords_list.append([2.5 * r0, yk, lz / 2.0])
    coords = np.array(coords_list, dtype=float)
    width = coords[:, 1].max() - coords[:, 1].min()
    ly = width + vac_y
    coords[:, 1] += 0.5 * (ly - width) - coords[:, 1].min()
    cell = np.diag([ax, ly, lz])
    return cell, coords


def write_pw_input(
    filepath: Path,
    calculation: str,
    prefix: str,
    outdir: str,
    cell: np.ndarray,
    coords: np.ndarray,
    kpts: Tuple[int, int, int],
    ecutwfc: float = 50.0,
    ecutrho: float = 500.0,
    degauss: float = 0.005,
    smearing: str = "mv",
    nspin: int = 1,
    cell_dofree: Optional[str] = None,
    etot_conv_thr: float = 1.0e-6,
    forc_conv_thr: float = 1.0e-4,
    conv_thr: float = 1.0e-8,
    mixing_beta: float = 0.4,
    electron_maxstep: int = 150,
    nstep: int = 100,
    fix_z: bool = True,
    starting_magnetization: Optional[Dict[str, float]] = None,
    species_labels: Optional[List[str]] = None,
    ion_dynamics: str = "bfgs",
) -> None:
    """Write a Quantum ESPRESSO pw.x input file."""
    nat = len(coords)
    if species_labels is None:
        species_labels = ["C"] * nat
    unique_species = list(dict.fromkeys(species_labels))
    ntyp = len(unique_species)

    lines = [
        "&CONTROL",
        f"  calculation = '{calculation}'",
        f"  prefix = '{prefix}'",
        f"  outdir = '{outdir}'",
        f"  pseudo_dir = '{PSEUDO_DIR}'",
        "  disk_io = 'none'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        f"  etot_conv_thr = {etot_conv_thr:.1e}",
        f"  forc_conv_thr = {forc_conv_thr:.1e}",
        f"  nstep = {nstep}",
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {nat}",
        f"  ntyp = {ntyp}",
        f"  ecutwfc = {ecutwfc}",
        f"  ecutrho = {ecutrho}",
        "  occupations = 'smearing'",
        f"  smearing = '{smearing}'",
        f"  degauss = {degauss}",
        f"  nspin = {nspin}",
    ]
    if nspin == 2 and starting_magnetization:
        for i, sp in enumerate(unique_species, start=1):
            if sp in starting_magnetization:
                lines.append(f"  starting_magnetization({i}) = {starting_magnetization[sp]}")
    lines += [
        "/",
        "&ELECTRONS",
        f"  conv_thr = {conv_thr:.1e}",
        f"  mixing_beta = {mixing_beta}",
        f"  electron_maxstep = {electron_maxstep}",
        "/",
    ]
    if calculation in ("relax", "vc-relax"):
        if ion_dynamics == "damp":
            lines += [
                "&IONS",
                "  ion_dynamics = 'damp'",
                "  pot_extrapolation = 'atomic'",
                "  wfc_extrapolation = 'none'",
                "/",
            ]
        else:
            lines += [
                "&IONS",
                f"  ion_dynamics = '{ion_dynamics}'",
                "  pot_extrapolation = 'second_order'",
                "  wfc_extrapolation = 'second_order'",
                "/",
            ]
    if calculation == "vc-relax":
        lines += [
            "&CELL",
            "  cell_dynamics = 'bfgs'",
            "  press = 0.0",
            "  press_conv_thr = 0.5",
            "  cell_factor = 1.5",
        ]
        if cell_dofree:
            lines.append(f"  cell_dofree = '{cell_dofree}'")
        lines.append("/")

    lines.append("ATOMIC_SPECIES")
    for sp in unique_species:
        lines.append(f"  {sp}  {C_MASS}  {PSEUDO_FILE}")

    lines.append("CELL_PARAMETERS (angstrom)")
    for row in cell:
        lines.append(f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}")

    lines.append("ATOMIC_POSITIONS (angstrom)")
    for sp, pos in zip(species_labels, coords):
        if fix_z and calculation in ("relax", "vc-relax"):
            lines.append(f"  {sp:<3s}  {pos[0]:16.10f}  {pos[1]:16.10f}  {pos[2]:16.10f}  1 1 0")
        else:
            lines.append(f"  {sp:<3s}  {pos[0]:16.10f}  {pos[1]:16.10f}  {pos[2]:16.10f}")

    lines.append("K_POINTS (automatic)")
    lines.append(f"  {kpts[0]} {kpts[1]} {kpts[2]} 0 0 0")

    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("\n".join(lines) + "\n")


def parse_pw_output(filepath: Path) -> Dict:
    """
    Parse final energy, cell parameters, atomic positions, stress tensor (kbar),
    convergence flags, magnetization, and wall time from a pw.x output file.
    """
    text = filepath.read_text(errors="replace")
    res: Dict = {
        "job_done": "JOB DONE." in text,
        "bfgs_converged": ("bfgs converged" in text) or ("damped dynamics converged" in text) or ("End of damped dynamics" in text),
        "energy_ry": None,
        "energy_ev": None,
        "cell_ang": None,
        "coords_ang": None,
        "stress_kbar": None,
        "total_force": None,
        "total_mag": None,
        "abs_mag": None,
        "wall_seconds": None,
    }

    # Final energy (last "!    total energy" line)
    energies = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", text)
    if energies:
        res["energy_ry"] = float(energies[-1])
        res["energy_ev"] = res["energy_ry"] * RY_TO_EV

    # Forces
    forces = re.findall(r"Total force\s+=\s+([-0-9.]+)", text)
    if forces:
        res["total_force"] = float(forces[-1])

    # Magnetization
    tmag = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", text)
    amag = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", text)
    if tmag:
        res["total_mag"] = float(tmag[-1])
    if amag:
        res["abs_mag"] = float(amag[-1])

    # Last stress tensor in kbar
    stress_blocks = re.findall(
        r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*[-0-9.]+\s*\n"
        r"\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s*\n"
        r"\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s*\n"
        r"\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)",
        text,
    )
    if stress_blocks:
        vals = [float(x) for x in stress_blocks[-1]]
        res["stress_kbar"] = np.array(vals).reshape(3, 3)

    # Parse final coordinates (and cell if vc-relax)
    # First get initial cell from "celldm(1)" or "crystal axes"
    lines = text.splitlines()

    # Check for "Begin final coordinates" block
    final_cell = None
    final_coords = None
    for idx, line in enumerate(lines):
        if "CELL_PARAMETERS" in line:
            unit = line.lower()
            mat = []
            for j in range(1, 4):
                mat.append([float(x) for x in lines[idx + j].split()[:3]])
            mat = np.array(mat)
            if "bohr" in unit:
                mat *= BOHR_TO_ANG
            final_cell = mat
        elif "ATOMIC_POSITIONS" in line:
            unit = line.lower()
            pts = []
            j = idx + 1
            while j < len(lines):
                parts = lines[j].split()
                if len(parts) >= 4 and re.match(r"^[A-Za-z][A-Za-z0-9_]*$", parts[0]):
                    try:
                        pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        j += 1
                        continue
                    except ValueError:
                        break
                break
            if pts:
                arr = np.array(pts)
                if "bohr" in unit:
                    arr *= BOHR_TO_ANG
                elif "crystal" in unit and final_cell is not None:
                    arr = arr @ final_cell
                final_coords = arr

    res["cell_ang"] = final_cell
    res["coords_ang"] = final_coords

    # Parse PWSCF wall time
    m = re.search(r"PWSCF\s+:\s+.*?CPU\s+([0-9.hms ]+)WALL", text)
    if m:
        wstr = m.group(1).strip()
        secs = 0.0
        mh = re.search(r"([0-9.]+)h", wstr)
        mm = re.search(r"([0-9.]+)m", wstr)
        ms = re.search(r"([0-9.]+)s", wstr)
        if mh:
            secs += float(mh.group(1)) * 3600.0
        if mm:
            secs += float(mm.group(1)) * 60.0
        if ms:
            secs += float(ms.group(1))
        res["wall_seconds"] = secs

    return res


def ribbon_width(coords_ang: np.ndarray) -> float:
    """Atom-to-atom width W = y_max - y_min in Angstrom."""
    return float(coords_ang[:, 1].max() - coords_ang[:, 1].min())


if __name__ == "__main__":
    for n in [4, 6, 8, 10, 12, 20, 25]:
        cell, coords = make_zgnr(n)
        print(f"ZGNR N={n:2d}: nat={len(coords):2d}, ax={cell[0,0]:.3f} A, W={ribbon_width(coords)/10:.3f} nm, Ly={cell[1,1]:.2f} A")
    for n in [7, 9, 11, 13, 17, 19]:
        cell, coords = make_agnr(n)
        print(f"AGNR N={n:2d}: nat={len(coords):2d}, ax={cell[0,0]:.3f} A, W={ribbon_width(coords)/10:.3f} nm, Ly={cell[1,1]:.2f} A")
