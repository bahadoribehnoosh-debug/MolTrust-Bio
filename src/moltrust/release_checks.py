
"""Fail-closed release checks; no model inference or docking performed here."""
import math, re
from pathlib import Path

def require_finite_tensor(tensor, label):
    import torch
    if not tensor.numel() or not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"Empty or non-finite tensor: {label}")

def validate_generation_log(text, historical=False):
    # Warning detection is not independent proof of graph-decoder provenance.
    if "fallback for molecule" in text.lower():
        raise RuntimeError("Known fallback warning detected; generation not accepted")
    if not re.search(r"^logits\s+finite=True\b", text, re.M):
        raise RuntimeError("Required finite-logit probe evidence missing")
    if "finite=False" in text:
        raise RuntimeError("Non-finite diagnostic tensor detected")
    marker = "PHASE1_DONE" if historical else "GENERATOR_OUTPUT_WRITTEN"
    if not re.search(r"^" + marker + r"\s*$", text, re.M):
        raise RuntimeError("Generator completion marker missing")

def validate_pdb(path, pdb_id, min_atoms=1000):
    lines = Path(path).read_text().splitlines()
    headers = [x for x in lines if x.startswith("HEADER")]
    if not headers or headers[0][62:66].strip().upper() != pdb_id.upper():
        raise RuntimeError("PDB header identity mismatch")
    atoms = [x for x in lines if x.startswith("ATOM  ")]
    if len(atoms) < min_atoms:
        raise RuntimeError(f"Incomplete PDB: {len(atoms)} protein atoms")
    if not any(x.strip() == "END" for x in lines):
        raise RuntimeError("Missing PDB END record")
    for line in atoms:
        if len(line) < 54 or not all(math.isfinite(float(line[a:b])) for a,b in ((30,38),(38,46),(46,54))):
            raise RuntimeError("Invalid PDB coordinates")
    if pdb_id.lower() == "1hsg":
        for chain in "AB":
            ca = {int(x[22:26]) for x in atoms if x[21]==chain and x[12:16].strip()=="CA"}
            if ca != set(range(1,100)):
                raise RuntimeError(f"Unexpected 1HSG chain {chain} residue numbering")
        ligand = [x for x in lines if x.startswith("HETATM") and x[17:20].strip()=="MK1" and x[76:78].strip().upper() not in ("H","D")]
        if len(ligand) != 45:
            raise RuntimeError(f"Expected 45 MK1 heavy atoms; found {len(ligand)}")
    return len(atoms)

def named_heavy_atoms(path, pdbqt=False):
    atoms = {}
    for line in Path(path).read_text().splitlines():
        if pdbqt and line.startswith("MODEL"):
            if int(line.split()[1]) != 1: break
        if pdbqt and line.startswith("ENDMDL"): break
        if not line.startswith(("ATOM  ","HETATM")): continue
        raw = line.split()[-1].upper() if pdbqt else line[76:78].strip().upper()
        if raw in {"H","HD","HS","D"}: continue
        el = {"A":"C","NA":"N","NS":"N","OA":"O","OS":"O","SA":"S"}.get(raw,raw) if pdbqt else raw
        if not el: raise RuntimeError("Missing atom element")
        name = line[12:16].strip()
        if not name or name in atoms: raise RuntimeError(f"Non-unique atom name: {name}")
        xyz = tuple(float(line[a:b]) for a,b in ((30,38),(38,46),(46,54)))
        if not all(map(math.isfinite,xyz)): raise RuntimeError("Non-finite atom coordinates")
        atoms[name]=(el,xyz)
    return atoms

def reference_rmsd(reference, pose, expected=45):
    """Fixed-frame, name-matched heavy atom RMSD, not symmetry-corrected."""
    a,b=named_heavy_atoms(reference),named_heavy_atoms(pose,True)
    if len(a)!=expected or set(a)!=set(b) or any(a[k][0]!=b[k][0] for k in a):
        raise RuntimeError("Reference/pose heavy atom correspondence mismatch")
    return math.sqrt(sum(sum((x-y)**2 for x,y in zip(a[k][1],b[k][1])) for k in a)/len(a))


def serial_heavy_atoms(path):
    """PDBQT atom serials in the first model, with checked elements/coordinates."""
    atoms = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("MODEL") and int(line.split()[1]) != 1:
            break
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        raw = line.split()[-1].upper()
        if raw in {"H", "HD", "HS", "D"}:
            continue
        el = {"A":"C", "NA":"N", "NS":"N", "OA":"O", "OS":"O", "SA":"S"}.get(raw, raw)
        serial = int(line[6:11])
        xyz = tuple(float(line[a:b]) for a,b in ((30,38),(38,46),(46,54)))
        if serial in atoms or not all(map(math.isfinite, xyz)):
            raise RuntimeError("Invalid or duplicate PDBQT atom serial/coordinates")
        atoms[serial] = (el, xyz)
    return atoms


def reference_diagnostic(reference, prepared, pose, expected=45, threshold=2.0):
    """Fixed-frame RMSD diagnostic; no symmetry correction or structural gate."""
    method = "prepared-PDBQT serials, matched to crystal by element and coordinates"
    try:
        a = named_heavy_atoms(reference)
        b, c = serial_heavy_atoms(prepared), serial_heavy_atoms(pose)
        if len(a) != expected or len(b) != expected or set(b) != set(c):
            raise RuntimeError("Heavy-atom count or serial correspondence mismatch")
        matched = set()
        squared = []
        for serial, (element, xyz) in b.items():
            if c[serial][0] != element:
                raise RuntimeError("Prepared/pose atom element mismatch")
            # Preparation should preserve heavy-atom coordinates, up to rounding.
            options = [k for k,(el,refxyz) in a.items() if el == element and
                       math.dist(xyz,refxyz) <= 0.02]
            if len(options) != 1 or options[0] in matched:
                raise RuntimeError("Crystal/prepared correspondence ambiguous or changed")
            key = options[0]
            matched.add(key)
            squared.append(math.dist(a[key][1],c[serial][1])**2)
        value = math.sqrt(sum(squared)/expected)
        return {"rmsd_angstrom":value, "threshold_angstrom":threshold,
                "matched_heavy_atoms":expected, "method":method,
                "symmetry_corrected":False, "hard_gate":False,
                "within_threshold":value <= threshold,
                "status":"within_threshold" if value <= threshold else "flagged"}
    except (RuntimeError, ValueError, OSError, IndexError) as exc:
        return {"rmsd_angstrom":None, "threshold_angstrom":threshold,
                "matched_heavy_atoms":None, "method":method,
                "symmetry_corrected":False, "hard_gate":False,
                "within_threshold":None, "status":"not_assessed", "reason":str(exc)}
