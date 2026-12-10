"""
Structure-based mutagenesis of HIV-1 protease resistance variants.

WHY NOT HOMOLOGY MODELLING
  Homology modelling rebuilds a protein from its sequence against a template.
  Here the template IS the target: 1HSG is the crystal structure, and the
  variant differs by a handful of point mutations. Rebuilding the whole fold
  from sequence would discard experimental coordinates and introduce error
  everywhere, to change three side chains.

  PDBFixer mutates in place: the crystallographic backbone is kept and only
  the mutated side chains are rebuilt. Call this what it is in the write-up -
  "structure-based mutagenesis", not "homology modelling".

WHAT IT IS AND IS NOT
  Side chains are placed by PDBFixer's internal rules, not energy-minimised
  against the rest of the protein, and the backbone does not relax. This is a
  reasonable receptor for comparative docking and is NOT a prediction of the
  mutant's true structure.

Mutation sets are from the Stanford HIV Drug Resistance Database
(https://hivdb.stanford.edu). Verify any set you use against it.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field
from pathlib import Path

WORK = Path(os.environ["HIV_ROUND_DIR"])

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
THREE_TO_ONE = {v: k for k, v in ONE_TO_THREE.items()}


# Clinically observed patterns, not invented combinations.
RESISTANCE_SETS = {
    "V82A":           ["V82A"],
    "I84V":           ["I84V"],
    "L90M":           ["L90M"],
    "M46I_L90M":      ["M46I", "L90M"],
    "M46I_I84V_L90M": ["M46I", "I84V", "L90M"],
    "M46L_I54V_V82A": ["M46L", "I54V", "V82A"],
    "V32I_I47V":      ["V32I", "I47V"],
}


@dataclass
class Variant:
    name: str
    mutations: list[str]
    chains: tuple[str, ...]
    pdb_path: Path
    n_atoms: int = 0
    verified: dict = field(default_factory=dict)


def observed_sequence(pdb: Path, chain: str) -> dict[int, str]:
    """One-letter residues keyed by the residue number in the file."""
    seq = {}
    for line in pdb.read_text().splitlines():
        if (line.startswith("ATOM") and line[21] == chain
                and line[12:16].strip() == "CA"):
            rn = line[17:20].strip()
            if rn in THREE_TO_ONE:
                seq[int(line[22:26])] = THREE_TO_ONE[rn]
    if not seq:
        raise RuntimeError(f"no CA atoms for chain {chain} in {pdb}")
    return seq


def check_and_format(mutations: list[str], seq: dict[int, str]) -> list[str]:
    """
    Turn 'V82A' into PDBFixer's 'VAL-82-ALA', asserting the wild-type residue
    is really there first. This is the check that catches a numbering
    mismatch before it becomes a result.
    """
    out = []
    for m in mutations:
        wt, pos, mut = m[0], int(m[1:-1]), m[-1]
        if pos not in seq:
            raise RuntimeError(
                f"{m}: residue {pos} absent from the structure "
                f"(range {min(seq)}-{max(seq)})")
        if seq[pos] != wt:
            raise RuntimeError(
                f"{m}: expected {wt} at position {pos}, structure has "
                f"{seq[pos]}. The mutation numbering does not match this "
                f"file - stop and check the source of the mutation set.")
        if mut not in ONE_TO_THREE:
            raise RuntimeError(f"{m}: '{mut}' is not a standard amino acid")
        out.append(f"{ONE_TO_THREE[wt]}-{pos}-{ONE_TO_THREE[mut]}")
        print(f"  [check] {m}: position {pos} is {wt} as expected "
              f"-> {out[-1]}")
    return out


def build_variant(set_name: str,
                  template: Path = WORK / "1hsg.pdb",
                  chains: tuple[str, ...] = ("A", "B"),
                  ph: float = 7.0) -> Variant:
    """
    Apply one resistance set to every chain of the homodimer.

    Both chains are mutated: protease is a homodimer of one gene product, so
    a resistant virus carries the substitution in both copies. Mutating one
    chain would model a heterodimer that does not exist.
    """
    try:
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile
    except ImportError as e:
        raise RuntimeError(
            "PDBFixer is not installed. Run:\n"
            "  !pip install -q pdbfixer-wheel\n"
            "or:\n"
            "  !conda install -y -c conda-forge pdbfixer"
        ) from e

    if set_name not in RESISTANCE_SETS:
        raise KeyError(f"unknown set {set_name!r}. "
                       f"Available: {sorted(RESISTANCE_SETS)}")
    mutations = RESISTANCE_SETS[set_name]

    print("=" * 68)
    print(f"MUTAGENESIS: {set_name}  ({'+'.join(mutations)})")
    print(f"template: {template}   chains: {', '.join(chains)}")
    print("=" * 68)

    verified = {}
    for ch in chains:
        seq = observed_sequence(template, ch)
        print(f"\nchain {ch}: {len(seq)} residues, {min(seq)}-{max(seq)}")
        verified[ch] = check_and_format(mutations, seq)

    fixer = PDBFixer(filename=str(template))
    fixer.removeHeterogens(keepWater=False)    # ligand and waters out

    for ch in chains:
        fixer.applyMutations(verified[ch], ch)

    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    dst = WORK / f"hivpr_{set_name}.pdb"
    with open(dst, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

    # ---- verify the file actually carries the mutations
    text = dst.read_text()
    n_atoms = sum(1 for l in text.splitlines() if l.startswith("ATOM"))
    if n_atoms < 1000:
        raise RuntimeError(f"{dst} has only {n_atoms} atoms - write failed")

    for ch in chains:
        new_seq = observed_sequence(dst, ch)
        for m in mutations:
            pos, mut = int(m[1:-1]), m[-1]
            if new_seq.get(pos) != mut:
                raise RuntimeError(f"Chain {ch}: {m} not verified in written structure")
            print(f"  [confirm] chain {ch} position {pos} is now {mut}")

    print(f"\n[model] {dst}  ({n_atoms} atoms, hydrogens added at pH {ph})")
    return Variant(name=set_name, mutations=mutations, chains=chains,
                   pdb_path=dst, n_atoms=n_atoms, verified=verified)


def receptor_from_variant(var: Variant):
    """Convert a mutated structure into a Vina-ready receptor + box.

    The box is taken from the wild-type crystal ligand, so wild type and
    variant are searched over the same volume and their scores comparable.
    """
    import docking

    rec = docking.prepare_receptor_pdbqt(var.pdb_path, output_name="receptor_mutant.pdbqt")
    box = docking.box_from_ligand(WORK / "mk1_ref.pdb")
    return rec, box