"""
Docking module. Design rules:
  * No hardcoded affinities. No fallback that invents a number.
  * Every external call checks its return code.
  * Every score is parsed from a file Vina actually wrote.
  * If a step cannot run, it raises.
"""

from __future__ import annotations

import os

import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

WORK = Path(os.environ["HIV_ROUND_DIR"])
VINA = Path("/kaggle/working/vina")          # absolute path, never a bare command


@dataclass(frozen=True)
class Target:
    name: str
    pdb_id: str
    resname: str                   # 3-letter HET code of the co-crystal ligand
    chains: tuple[str, ...]        # protein chains that form the binding site
    ref_drug: str
    expected: tuple[float, float]  # range the positive control must hit
    n_lig_atoms: tuple[int, int]   # sanity bounds on the ligand selection
    note: str = ""


TARGETS = {
    # The validation target. LlaMole CAN be conditioned on this: 'HIV' is one
    # of MolQA's three drug properties. Protease is a homodimer and the
    # ligand sits at the A/B interface, so BOTH chains are the receptor.
    "hivpr": Target(
        name="HIV-1 protease",
        pdb_id="1hsg", resname="MK1", chains=("A", "B"),
        ref_drug="indinavir (L-735,524)",
        expected=(-13.0, -8.0), n_lig_atoms=(40, 55),
        note="conditioning is real here: MolQA property 'HIV'",
    ),
    "bace1": Target(
        name="Beta-secretase 1 (BACE1)",
        pdb_id="5hu1", resname="66F", chains=("A",),
        ref_drug="verubecestat (MK-8931)",
        expected=(-11.5, -7.5), n_lig_atoms=(20, 40),
        note="MolQA property 'BACE' exists, but the whole inhibitor class "
             "failed in phase 2/3",
    ),
    "ache": Target(
        name="Acetylcholinesterase (AChE)",
        pdb_id="4ey7", resname="E20", chains=("A",),
        ref_drug="donepezil",
        expected=(-13.0, -9.5), n_lig_atoms=(20, 40),
        note="NO LlaMole condition exists for this target; selection is "
             "docking-only",
    ),
}


def ensure_vina() -> Path:
    """Download the static Vina binary and prove it executes."""
    if not VINA.exists():
        url = ("https://github.com/ccsb-scripps/AutoDock-Vina/releases/"
               "download/v1.2.5/vina_1.2.5_linux_x86_64")
        urllib.request.urlretrieve(url, VINA)
    VINA.chmod(0o755)

    out = subprocess.run([str(VINA), "--version"], capture_output=True, text=True)
    if out.returncode != 0 or "1.2.5" not in out.stdout:
        raise RuntimeError(f"Vina binary will not run: {out.stderr.strip()}")
    print(f"[vina] {out.stdout.strip()}  ->  {VINA}")
    return VINA


def ensure_obabel() -> str:
    exe = shutil.which("obabel")
    if exe is None:
        raise RuntimeError("obabel not found. Run: !apt-get -qq install -y openbabel")
    return exe


def run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    """subprocess wrapper that never swallows a failure."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"{what} failed (exit {p.returncode})\n"
            f"  cmd:    {' '.join(cmd)}\n"
            f"  stderr: {p.stderr.strip()[:2000]}"
        )
    return p


def fetch_pdb(pdb_id: str) -> Path:
    """Validate both cached and freshly downloaded structures."""
    from release_checks import validate_pdb
    dst = WORK / f"{pdb_id}.pdb"
    if not dst.exists():
        tmp = dst.with_suffix(".pdb.part")
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", tmp)
        validate_pdb(tmp, pdb_id)
        tmp.replace(dst)
    n_atoms = validate_pdb(dst, pdb_id)
    print(f"[pdb] {dst}  ({n_atoms} protein atoms; validated)")
    return dst


def split_receptor_and_ligand(pdb: Path, tgt: Target) -> tuple[Path, Path]:
    """
    Receptor = protein ATOM records of the named chains. No waters, glycans, ions.
    Ligand   = HETATM records matching resname exactly, not 'everything that
               is not in a blocklist'.
    """
    resname, chains = tgt.resname, set(tgt.chains)
    rec_lines, lig_by_chain = [], {}
    selected = {}
    for line in pdb.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        key = (line[:6], line[12:16], line[17:27])
        alt = line[16]
        rank = (float(line[54:60].strip() or 0), alt == " ", alt == "A", -ord(alt))
        if key not in selected or rank > selected[key][0]:
            selected[key] = (rank, line[:16] + " " + line[17:])
    for _, line in selected.values():
        if line.startswith("ATOM") and line[21] in chains:
            rec_lines.append(line)
        elif line.startswith("HETATM") and line[17:20].strip() == resname:
            lig_by_chain.setdefault(line[21], []).append(line)

    if not lig_by_chain:
        raise RuntimeError(f"No HETATM with resname {resname} anywhere in {pdb}")

    lig_chain = sorted(lig_by_chain)[0]
    lig_lines = lig_by_chain[lig_chain]
    if len(lig_by_chain) > 1:
        print(f"[split] {resname} present in chains {sorted(lig_by_chain)} - "
              f"using chain {lig_chain}")

    rec = WORK / "receptor_clean.pdb"
    lig = WORK / f"{resname.lower()}_ref.pdb"
    with_ter = []
    for line in rec_lines:
        if with_ter and with_ter[-1][21] != line[21]:
            with_ter.append("TER")
        with_ter.append(line)
    rec.write_text("\n".join(with_ter) + "\nTER\nEND\n")
    lig.write_text("\n".join(lig_lines) + "\nEND\n")

    print(f"[split] receptor {len(rec_lines)} atoms from chain(s) "
          f"{','.join(sorted(chains))} | {resname} {len(lig_lines)} atoms")
    if len(rec_lines) < 500:
        raise RuntimeError(
            f"receptor has only {len(rec_lines)} atoms from chains "
            f"{sorted(chains)} - is the chain ID right?")
    lo, hi = tgt.n_lig_atoms
    if not lo <= len(lig_lines) <= hi:
        raise RuntimeError(
            f"{resname} has {len(lig_lines)} atoms - expected {lo}..{hi}. "
            "Selection is wrong (are glycans or ions being picked up?).")
    return rec, lig


def prepare_receptor_pdbqt(rec_pdb: Path, output_name: str = "receptor.pdbqt") -> Path:
    out = WORK / output_name
    if rec_pdb.resolve() == out.resolve():
        raise RuntimeError("Receptor input and output must differ")
    out.unlink(missing_ok=True)
    run([ensure_obabel(), str(rec_pdb), "-O", str(out), "-xr", "-p", "7.4"],
        "receptor pdbqt conversion")
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError("receptor.pdbqt was not written")
    print(f"[receptor] {out}  ({out.stat().st_size // 1024} KB)")
    return out


@dataclass
class Box:
    cx: float; cy: float; cz: float
    sx: float = 22.0; sy: float = 22.0; sz: float = 22.0

    def write_config(self, receptor: Path, ligand: Path, out: Path,
                     exhaustiveness: int = 16, seed: int = 42) -> Path:
        cfg = out.with_suffix(".config.txt")
        cfg.write_text(
            f"receptor = {receptor}\n"
            f"ligand = {ligand}\n"
            f"out = {out}\n"
            f"center_x = {self.cx:.3f}\n"
            f"center_y = {self.cy:.3f}\n"
            f"center_z = {self.cz:.3f}\n"
            f"size_x = {self.sx}\nsize_y = {self.sy}\nsize_z = {self.sz}\n"
            f"exhaustiveness = {exhaustiveness}\nseed = {seed}\nnum_modes = 9\n"
        )
        return cfg


def box_from_ligand(lig_pdb: Path, padding: float = 8.0) -> Box:
    xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                    for l in lig_pdb.read_text().splitlines()
                    if l.startswith(("ATOM", "HETATM"))])
    c = xyz.mean(axis=0)
    span = xyz.max(axis=0) - xyz.min(axis=0) + 2 * padding
    b = Box(*c, *np.clip(span, 18.0, 30.0))
    print(f"[box] center ({b.cx:.2f}, {b.cy:.2f}, {b.cz:.2f}) "
          f"size ({b.sx:.1f}, {b.sy:.1f}, {b.sz:.1f})")
    return b


def strip_salt(smiles: str) -> tuple[str, Chem.Mol]:
    """Keep the largest organic fragment, so a trailing .Cl loses the HCl."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES: {smiles}")
    parent = rdMolStandardize.LargestFragmentChooser().choose(mol)
    parent = rdMolStandardize.Uncharger().uncharge(parent)
    out = Chem.MolToSmiles(parent)
    if out != Chem.MolToSmiles(mol):
        print(f"[salt] stripped: {smiles}  ->  {out}")
    return out, parent


def smiles_to_pdbqt(smiles: str, name: str, seed: int = 0xf00d) -> Path:
    """3D embed + MMFF, then convert. Single component is enforced, not assumed."""
    (WORK / f"{name}_docked.pdbqt").unlink(missing_ok=True)
    (WORK / f"{name}.pdbqt").unlink(missing_ok=True)
    clean, mol = strip_salt(smiles)
    if "." in clean:
        raise RuntimeError(f"{name}: still multi-component after stripping: {clean}")

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        params.maxIterations = 2000
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"{name}: ETKDGv3 embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        conv = AllChem.MMFFOptimizeMolecule(mol, maxIters=4000)
    elif AllChem.UFFHasAllMoleculeParams(mol):
        conv = AllChem.UFFOptimizeMolecule(mol, maxIters=4000)
    else:
        raise RuntimeError(f"{name}: no MMFF94 or UFF parameters")
    if conv != 0:
        raise RuntimeError(f"{name}: force-field optimisation did not converge")

    sdf = WORK / f"{name}.sdf"
    w = Chem.SDWriter(str(sdf)); w.write(mol); w.close()

    out = WORK / f"{name}.pdbqt"
    out.unlink(missing_ok=True)
    # no -m: a split would leave `out` missing and we would never know
    run([ensure_obabel(), str(sdf), "-O", str(out),
         "--partialcharge", "gasteiger"], f"{name} pdbqt conversion")
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"{name}: obabel reported success but {out} is missing")

    n_models = out.read_text().count("MODEL ")
    if n_models > 1:
        raise RuntimeError(f"{name}: {n_models} models in one pdbqt - cannot dock")
    print(f"[ligand] {name}: {clean}")
    return out


def pdb_to_pdbqt(lig_pdb: Path, name: str) -> Path:
    """For the crystal ligand, which already has a valid pose."""
    out = WORK / f"{name}.pdbqt"
    out.unlink(missing_ok=True)
    run([ensure_obabel(), str(lig_pdb), "-O", str(out), "-h",
         "--partialcharge", "gasteiger"], f"{name} pdbqt conversion")
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f"{name}: missing fresh PDBQT")
    return out


_VINA_RESULT = re.compile(r"^REMARK VINA RESULT:\s+(-?\d+\.\d+)")


def parse_affinity(pdbqt_out: Path) -> float:
    if not pdbqt_out.exists():
        raise RuntimeError(f"Vina produced no output file: {pdbqt_out}")
    for line in pdbqt_out.read_text().splitlines():
        m = _VINA_RESULT.match(line)
        if m:
            return float(m.group(1))
    raise RuntimeError(f"No 'REMARK VINA RESULT' in {pdbqt_out} - no pose produced")


def dock(ligand_pdbqt: Path, receptor_pdbqt: Path, box: Box,
         name: str, exhaustiveness: int = 16) -> float:
    out = WORK / f"{name}_docked.pdbqt"
    out.unlink(missing_ok=True)
    cfg = box.write_config(receptor_pdbqt, ligand_pdbqt, out, exhaustiveness)
    run([str(ensure_vina()), "--config", str(cfg)], f"Vina docking of {name}")
    score = parse_affinity(out)          # raises if absent
    print(f"[dock] {name}: {score:.2f} kcal/mol   ({out.name})")
    return score


def prepare_target(key: str) -> tuple[Target, Path, Box]:
    """Fetch, split, convert, define the box. Shared by control and screening."""
    tgt = TARGETS[key]
    ensure_vina()
    pdb = fetch_pdb(tgt.pdb_id)
    rec_pdb, lig_pdb = split_receptor_and_ligand(pdb, tgt)
    receptor = prepare_receptor_pdbqt(rec_pdb)
    box = box_from_ligand(lig_pdb)
    return tgt, receptor, box


def positive_control(key: str = "hivpr") -> float:
    """
    Redock the co-crystal ligand into its own receptor.
    Run this FIRST, every session. If it fails, stop and fix the setup -
    do not interpret any other docking score.
    """
    tgt = TARGETS[key]
    print("=" * 66)
    print(f"POSITIVE CONTROL: {tgt.ref_drug} -> {tgt.pdb_id.upper()} ({tgt.name})")
    if tgt.note:
        print(f"note: {tgt.note}")
    print("=" * 66)

    tgt, receptor, box = prepare_target(key)
    lig_pdb = WORK / f"{tgt.resname.lower()}_ref.pdb"
    lig = pdb_to_pdbqt(lig_pdb, f"{key}_ref")

    score = dock(lig, receptor, box, f"{key}_ref", exhaustiveness=32)

    lo, hi = tgt.expected
    if not lo <= score <= hi:
        raise RuntimeError(
            f"POSITIVE CONTROL FAILED for {key}: {score:.2f} kcal/mol, "
            f"expected {lo}..{hi}.\n"
            "Do not interpret any other docking score until this passes.\n"
            "Check: box placement, receptor protonation, ligand charges."
        )
    if key == "hivpr":
        from release_checks import reference_diagnostic
        from provenance import write_json
        report = reference_diagnostic(lig_pdb, lig, WORK / f"{key}_ref_docked.pdbqt")
        write_json(WORK / "results/reference_rmsd.json", report)
        print("Control RMSD diagnostic (not a hard gate):", report)
    print(f"\nPOSITIVE CONTROL SCORE WINDOW PASSED: {score:.2f} kcal/mol\n")
    return score

