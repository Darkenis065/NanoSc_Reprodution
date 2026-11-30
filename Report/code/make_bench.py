#!/usr/bin/env python3
"""Create benchmark QE inputs and verify all initial C-C bond lengths."""
from pathlib import Path
import numpy as np
from gnr_tools import make_bulk_graphene, make_zgnr, make_agnr, write_pw_input

BASE = Path("/home/darkenis/Programme/Nano_Simulation/runs/bench")


def verify_bonds(name, cell, coords, expected_r0=1.422):
    """Check nearest-neighbor distances under periodic boundary conditions."""
    nat = len(coords)
    nns = []
    for i in range(nat):
        dists = []
        for j in range(nat):
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    if i == j and sx == 0 and sy == 0:
                        continue
                    diff = coords[j] - coords[i] + sx * cell[0] + sy * cell[1]
                    d = np.linalg.norm(diff)
                    if d < 1.8:
                        dists.append(d)
        nns.append(len(dists))
        for d in dists:
            assert abs(d - expected_r0) < 1e-4, f"{name}: bad bond {d}"
    print(f"{name}: OK (nat={nat}, coord numbers={sorted(set(nns))}, count(cn=2)={nns.count(2)}, count(cn=3)={nns.count(3)})")


# 1. Bulk graphene
cell, coords = make_bulk_graphene()
verify_bonds("bulk", cell, coords)
write_pw_input(
    BASE / "bulk_vcrelax.in",
    calculation="vc-relax",
    prefix="bulk",
    outdir=str(BASE / "tmp_bulk"),
    cell=cell,
    coords=coords,
    kpts=(8, 16, 1),
    cell_dofree="2Dxy",
)

# 2. ZGNR N=4, nspin=1
cell, coords = make_zgnr(4)
verify_bonds("zgnr4", cell, coords)
write_pw_input(
    BASE / "zgnr4_nspin1.in",
    calculation="vc-relax",
    prefix="z4s1",
    outdir=str(BASE / "tmp_z4s1"),
    cell=cell,
    coords=coords,
    kpts=(16, 1, 1),
    nspin=1,
    cell_dofree="x",
)

# 3. ZGNR N=4, nspin=2 (antiferromagnetic edges: bottom edge C1 +, top edge C2 -)
sp = ["C"] * len(coords)
y_min = coords[:, 1].min()
y_max = coords[:, 1].max()
for i, pos in enumerate(coords):
    if abs(pos[1] - y_min) < 1e-3:
        sp[i] = "C1"
    elif abs(pos[1] - y_max) < 1e-3:
        sp[i] = "C2"
write_pw_input(
    BASE / "zgnr4_nspin2.in",
    calculation="vc-relax",
    prefix="z4s2",
    outdir=str(BASE / "tmp_z4s2"),
    cell=cell,
    coords=coords,
    kpts=(16, 1, 1),
    nspin=2,
    cell_dofree="x",
    species_labels=sp,
    starting_magnetization={"C1": 0.5, "C2": -0.5, "C": 0.0},
)

# 4. AGNR N=7, nspin=1
cell, coords = make_agnr(7)
verify_bonds("agnr7", cell, coords)
write_pw_input(
    BASE / "agnr7_nspin1.in",
    calculation="vc-relax",
    prefix="a7s1",
    outdir=str(BASE / "tmp_a7s1"),
    cell=cell,
    coords=coords,
    kpts=(8, 1, 1),
    nspin=1,
    cell_dofree="x",
)

# Also verify ZGNR N=25 and AGNR N=19 bonds
verify_bonds("zgnr25", *make_zgnr(25))
verify_bonds("agnr19", *make_agnr(19))
