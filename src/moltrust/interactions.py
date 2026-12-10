"""
Protein-ligand interaction map, measured from the docked pose.

WHAT THIS REPLACES
  An earlier version of this notebook produced contact residues like this:

      if h_donors > 0: residues.append("Ser200")

  That is a conditional on a 2D descriptor, not a measurement. No structure
  was read and no pose existed. The residue names were also Torpedo
  californica numbering reported for a human structure.

  Everything below is computed from coordinates in the docked pose file and
  the receptor file. Residue names and numbers come out of the receptor, so
  they cannot disagree with the structure being docked.

GEOMETRIC CRITERIA
  Polar proximity : N/O to N/O, 2.5 - 3.5 A (column no_proximity_pairs). No
                    angle term, because the docked pose's hydrogens are
                    placed by OpenBabel rather than observed.
  Hydrophobic     : C to C, under 4.5 A.
  Any contact     : any heavy atom pair under 4.0 A; residue rows extend to 4.5 A.

  These are distance criteria, not an energy decomposition. Call them
  contacts, not interaction energies.

SANITY FLOOR
  Nothing below 2.2 A is a non-bonded contact; that is covalent bond length.
  A pose producing such distances is clashing, and the function raises rather
  than reporting it as a close interaction.
"""

from __future__ import annotations

import os

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ["HIV_ROUND_DIR"])

HBOND_MIN, HBOND_MAX = 2.5, 3.5
HYDROPHOBIC_MAX = 4.5
CONTACT_MAX = 4.0
CLASH_FLOOR = 2.2


def _element(line: str) -> str:
    el = line[76:78].strip()
    if not el:
        el = line[12:16].strip()[0]
    return el.upper()


def read_receptor(path: Path) -> list[dict]:
    """Heavy atoms of the protein, with the residue they belong to."""
    atoms = []
    for l in path.read_text().splitlines():
        if not l.startswith("ATOM"):
            continue
        el = _element(l)
        if el.startswith("H"):
            continue
        atoms.append({
            "element": el,
            "resname": l[17:20].strip(),
            "chain": l[21],
            "resnum": int(l[22:26]),
            "atom": l[12:16].strip(),
            "xyz": np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]),
        })
    if not atoms:
        raise RuntimeError(f"no protein heavy atoms in {path}")
    return atoms


def read_pose(path: Path, model: int = 1) -> list[dict]:
    """Heavy atoms of one model from a Vina output PDBQT."""
    atoms, current = [], 0
    for l in path.read_text().splitlines():
        if l.startswith("MODEL"):
            current = int(l.split()[1])
        elif l.startswith("ENDMDL") and current == model:
            break
        elif l.startswith(("ATOM", "HETATM")) and current in (0, model):
            atom_type = l.split()[-1].upper()
            elements = {"A":"C", "C":"C", "N":"N", "NA":"N", "NS":"N", "O":"O", "OA":"O", "OS":"O", "S":"S", "SA":"S", "H":"H", "HD":"H", "HS":"H", "F":"F", "CL":"CL", "BR":"BR", "I":"I", "P":"P", "MG":"MG", "MN":"MN", "ZN":"ZN", "CA":"CA", "FE":"FE"}
            if atom_type not in elements:
                raise RuntimeError(f"Unsupported PDBQT atom type {atom_type!r} in {path}; cannot assign elements reliably")
            el = elements[atom_type]
            if el == "H":
                continue
            atoms.append({
                "element": el,
                "atom": l[12:16].strip(),
                "xyz": np.array([float(l[30:38]), float(l[38:46]),
                                 float(l[46:54])]),
            })
    if not atoms:
        raise RuntimeError(f"no ligand heavy atoms in model {model} of {path}")
    return atoms


def analyse(pose_pdbqt: Path, receptor_pdb: Path,
            model: int = 1, verbose: bool = True) -> pd.DataFrame:
    """
    Every receptor residue within contact distance of the ligand, with the
    closest approach and the kind of contact.
    """
    lig = read_pose(pose_pdbqt, model)
    rec = read_receptor(receptor_pdb)

    L = np.array([a["xyz"] for a in lig])
    R = np.array([a["xyz"] for a in rec])
    D = np.linalg.norm(R[:, None, :] - L[None, :, :], axis=2)   # rec x lig

    if not np.isfinite(D).all():
        raise RuntimeError("Non-finite coordinate distance")
    dmin = float(D.min())
    if dmin < CLASH_FLOOR:
        i, j = np.unravel_index(D.argmin(), D.shape)
        raise RuntimeError(
            f"closest contact is {dmin:.2f} A "
            f"({rec[i]['resname']}{rec[i]['resnum']}:{rec[i]['atom']} to "
            f"{lig[j]['atom']}). Below {CLASH_FLOOR} A is covalent bond "
            "length, not a non-bonded contact - this pose is clashing.")

    per_res = defaultdict(lambda: {"min_dist": 99.0, "no_proximity_pairs": 0,
                                   "hydrophobic": 0, "contacts": 0,
                                   "closest_pair": ""})
    for i, ra in enumerate(rec):
        for j, la in enumerate(lig):
            d = D[i, j]
            if d > HYDROPHOBIC_MAX:
                continue
            key = (ra["chain"], ra["resnum"], ra["resname"])
            e = per_res[key]
            if d < e["min_dist"]:
                e["min_dist"] = float(d)
                e["closest_pair"] = f"{ra['atom']}...{la['atom']}"
            if d <= CONTACT_MAX:
                e["contacts"] += 1
            if (ra["element"] in {"N", "O"} and la["element"] in {"N", "O"}
                    and HBOND_MIN <= d <= HBOND_MAX):
                e["no_proximity_pairs"] += 1
            if ra["element"] == "C" and la["element"] == "C" and d <= HYDROPHOBIC_MAX:
                e["hydrophobic"] += 1

    rows = [{"chain": c, "resnum": n, "resname": rn,
             "residue": f"{rn}{n}", **v} for (c, n, rn), v in per_res.items()]
    df = (pd.DataFrame(rows, columns=["chain", "resnum", "resname", "residue", "min_dist", "no_proximity_pairs", "hydrophobic", "contacts", "closest_pair"])
            .sort_values("min_dist")
            .reset_index(drop=True))
    df["min_dist"] = df.min_dist.round(2)
    df.attrs["geometry_diagnostic"] = "no_contacts_within_4.5A" if df.empty else "contacts_present"
    df.attrs["closest_distance_A"] = dmin
    if df.empty and verbose:
        print(f"DIAGNOSTIC FLAG: no residues within 4.5 A; nearest distance {dmin:.2f} A")

    if verbose:
        print("=" * 72)
        print(f"INTERACTION MAP   pose: {pose_pdbqt.name}  model {model}")
        print(f"receptor: {receptor_pdb.name}")
        print("=" * 72)
        print(f"ligand heavy atoms: {len(lig)}   "
              f"closest approach: {dmin:.2f} A")
        print(f"residues within {HYDROPHOBIC_MAX} A: {len(df)}")
        hb = df[df.no_proximity_pairs > 0]
        print(f"residues with an N/O..N/O pair in {HBOND_MIN}-{HBOND_MAX} A: "
              f"{len(hb)}")
        print()
        print(df[["chain", "residue", "min_dist", "closest_pair",
                  "no_proximity_pairs", "hydrophobic", "contacts"]].head(15).to_string(index=False))
        print()
        print("Distance criteria only. No angle term and no energy "
              "decomposition, so these are contacts, not interaction energies.")
        print("Hydrogens in the pose were placed by OpenBabel, not observed.")
    return df


def compare(pose_a: Path, pose_b: Path, receptor_a: Path, receptor_b: Path,
            label_a: str = "A", label_b: str = "B") -> pd.DataFrame:
    """Which residues does one pose contact that the other does not."""
    da = analyse(pose_a, receptor_a, verbose=False).set_index(["chain", "resnum"])
    db = analyse(pose_b, receptor_b, verbose=False).set_index(["chain", "resnum"])
    rows = []
    for key in sorted(set(da.index) | set(db.index)):
        rows.append({"chain": key[0], "resnum": key[1],
            f"{label_a}_residue": da.loc[key, "residue"] if key in da.index else None,
            f"{label_b}_residue": db.loc[key, "residue"] if key in db.index else None,
            f"{label_a}_dist": da.loc[key, "min_dist"] if key in da.index else None,
            f"{label_b}_dist": db.loc[key, "min_dist"] if key in db.index else None,
            "only_in": label_a if key not in db.index else label_b if key not in da.index else ""})
    return pd.DataFrame(rows)
