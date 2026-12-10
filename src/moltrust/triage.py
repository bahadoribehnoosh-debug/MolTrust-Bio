"""
Triage: why does a generated molecule fail before docking?

Runs each SMILES through the gates one at a time and records the first
failure with its reason. This is a DIAGNOSTIC REPORT, not a fallback:
nothing here invents a score, and a molecule that fails is reported as
failed, never substituted.
"""

from __future__ import annotations

import os

import subprocess
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

WORK = Path(os.environ["HIV_ROUND_DIR"]) / "triage"
WORK.mkdir(parents=True, exist_ok=True)

VINA_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I",
                 "Mg", "Mn", "Zn", "Ca", "Fe"}


@dataclass
class Report:
    smiles: str
    stage: str = "ok"
    reason: str = ""
    parent_smiles: str = ""
    n_frags: int | None = None
    mw: float = float("nan")
    logp: float = float("nan")
    rotb: int | None = None
    heavy: int | None = None
    bad_elements: str = ""
    pdbqt: str = ""


def triage_one(smiles: str, idx: int = 0, do_pdbqt: bool = True) -> Report:
    r = Report(smiles=smiles)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        if raw is None:
            r.stage, r.reason = "parse", "SMILES syntax is invalid"
        else:
            try:
                Chem.SanitizeMol(raw)
                r.stage, r.reason = "parse", "unknown parse failure"
            except Exception as e:
                r.stage, r.reason = "sanitize", str(e).split("\n")[0][:160]
        return r

    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        r.stage = "wildcard"
        r.reason = "contains '*' dummy atoms - a fragment, not a molecule"
        return r

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    r.n_frags = len(frags)
    parent = rdMolStandardize.LargestFragmentChooser().choose(mol)
    parent = rdMolStandardize.Uncharger().uncharge(parent)
    r.parent_smiles = Chem.MolToSmiles(parent)
    if r.n_frags > 1:
        print(f"[salt] {smiles}\n    -> {r.parent_smiles}")

    if parent.GetNumHeavyAtoms() < 6:
        r.stage = "too_small"
        r.reason = f"parent has only {parent.GetNumHeavyAtoms()} heavy atoms"
        return r

    r.heavy = parent.GetNumHeavyAtoms()
    r.mw = round(Descriptors.MolWt(parent), 2)
    r.logp = round(Descriptors.MolLogP(parent), 2)
    r.rotb = Descriptors.NumRotatableBonds(parent)

    bad = {a.GetSymbol() for a in parent.GetAtoms()} - VINA_ELEMENTS
    if bad:
        r.bad_elements = ",".join(sorted(bad))
        r.stage = "element"
        r.reason = f"Vina has no parameters for: {r.bad_elements}"
        return r

    if r.rotb > 32:
        r.stage = "too_flexible"
        r.reason = f"{r.rotb} rotatable bonds - Vina's torsion limit is 32"
        return r

    molH = Chem.AddHs(parent)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xf00d
    if AllChem.EmbedMolecule(molH, params) != 0:
        params.useRandomCoords = True
        params.maxIterations = 2000
        if AllChem.EmbedMolecule(molH, params) != 0:
            r.stage = "embed"
            r.reason = "ETKDGv3 could not generate a 3D conformer"
            return r

    if AllChem.MMFFHasAllMoleculeParams(molH):
        conv, ff = AllChem.MMFFOptimizeMolecule(molH, maxIters=4000), "MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(molH):
        conv, ff = AllChem.UFFOptimizeMolecule(molH, maxIters=4000), "UFF"
    else:
        r.stage = "forcefield"
        r.reason = "neither MMFF94 nor UFF has parameters for this molecule"
        return r
    if conv != 0:
        r.stage = "forcefield"
        r.reason = f"{ff} optimisation did not converge in 4000 steps"
        return r

    if not do_pdbqt:
        return r

    obabel = shutil.which("obabel")
    if obabel is None:
        r.stage, r.reason = "obabel", "obabel is not installed"
        return r

    sdf = WORK / f"lig{idx:03d}.sdf"
    out = WORK / f"lig{idx:03d}.pdbqt"
    out.unlink(missing_ok=True)
    w = Chem.SDWriter(str(sdf)); w.write(molH); w.close()

    p = subprocess.run([obabel, str(sdf), "-O", str(out),
                        "--partialcharge", "gasteiger"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        r.stage, r.reason = "obabel", p.stderr.strip().split("\n")[-1][:160]
        return r
    if not out.exists() or out.stat().st_size == 0:
        r.stage = "obabel"
        r.reason = "obabel exited 0 but wrote no file (check for -m splitting)"
        return r

    text = out.read_text()
    if text.count("MODEL ") > 1:
        r.stage, r.reason = "obabel", f"{text.count('MODEL ')} models in one pdbqt"
        return r
    if "ROOT" not in text:
        r.stage, r.reason = "pdbqt", "no ROOT record - no torsion tree built"
        return r

    r.pdbqt = str(out)
    return r


def triage(smiles_list: list[str], do_pdbqt: bool = True) -> pd.DataFrame:
    rows = [asdict(triage_one(s, i, do_pdbqt)) for i, s in enumerate(smiles_list)]
    df = pd.DataFrame(rows)

    print("\n" + "=" * 70)
    print(f"TRIAGE: {len(df)} molecules")
    print("=" * 70)
    for stage, n in df["stage"].value_counts().items():
        label = "PASSED triage checks" if stage == "ok" else f"failed at: {stage}"
        print(f"  {n:>4}  {label}")
    print()
    for _, row in df[df.stage != "ok"].iterrows():
        print(f"  [{row.stage}] {row.smiles[:70]}")
        print(f"          -> {row.reason}")
    print("=" * 70 + "\n")
    return df