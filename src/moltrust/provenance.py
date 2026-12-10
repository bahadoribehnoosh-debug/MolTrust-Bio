
import os, json, hashlib, math
from pathlib import Path

def work():
    return Path(os.environ["HIV_ROUND_DIR"])

def session():
    return Path(os.environ["HIV_RUN_DIR"])

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)

def finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False

def one_generated():
    data = json.loads((work() / "llamole_outputs.json").read_text())
    if data["n_requested"] != 1 or len(data["generated"]) != 1:
        raise RuntimeError("This validation notebook supports exactly one molecule per round")
    return data["generated"][0]

def bind_prediction(preds, parent):
    import pandas as pd
    df = preds.copy() if isinstance(preds, pd.DataFrame) else pd.DataFrame([preds])
    if len(df) != 1:
        raise RuntimeError("ADMET must return exactly one row for the submitted molecule")
    if "smiles" in df.columns:
        if df.smiles.iloc[0] != parent:
            raise RuntimeError("ADMET molecule identity mismatch")
    elif isinstance(df.index[0], str) and df.index[0] != parent:
        raise RuntimeError("ADMET index molecule identity mismatch")
    else:
        df.insert(0, "smiles", parent)
    return df.reset_index(drop=True)

def seal(name, files, **metadata):
    root = work()
    record = dict(metadata, run_id=session().name, round_dir=root.name,
                  files={str(Path(f).relative_to(root)): digest(f) for f in files})
    write_json(root / name, record)
    return record

def verify(name):
    root = work()
    record = json.loads((root / name).read_text())
    if record["run_id"] != session().name or record["round_dir"] != root.name:
        raise RuntimeError("Artifact manifest belongs to a different run or round")
    if not isinstance(record.get("files"), dict) or not record["files"]:
        raise RuntimeError("Manifest has no recorded artifacts")
    for f, expected in record["files"].items():
        target = (root / f).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f"Missing or out-of-scope artifact: {f}")
        if digest(target) != expected:
            raise RuntimeError(f"Artifact changed since successful computation: {f}")
        if f == "release_checks.py" and digest(root.parent.parent.parent / "release_checks.py") != expected:
            raise RuntimeError("Active release_checks.py differs from sealed copy")
    return record

def bind_docking(candidate_tag, parent):
    root = work()
    generation = json.loads((root / "generation_provenance.json").read_text())
    if generation["generation_sha256"] != digest(root / "llamole_outputs.json"):
        raise RuntimeError("Generation artifact differs from logged generation")
    files = [root / f for f in ("llamole_outputs.json", "generation_provenance.json", "generation.log", "generation_script.py", "1hsg.pdb", "receptor_clean.pdb", "receptor.pdbqt", "mk1_ref.pdb", "hivpr_ref.pdbqt", "hivpr_ref_docked.pdbqt", f"{candidate_tag}.pdbqt", f"{candidate_tag}_docked.pdbqt", f"{candidate_tag}_docked.config.txt", "hivpr_ref_docked.config.txt", "results/admet_ai.csv", "results/triage.csv", "results/hivpr_candidates.csv", "results/reference_rmsd.json", "control_manifest.json")]
    return seal("docking_manifest.json", files, candidate_tag=candidate_tag, parent_smiles=parent, generated_smiles=one_generated()["smiles"])

def bind_contacts():
    rec = verify("docking_manifest.json")
    root = work()
    return seal("contacts_manifest.json", [root / f for f in ("docking_manifest.json", "results/contacts_candidate.csv", "results/contacts_indinavir.csv", "results/contacts_candidate_geometry.json", "results/contacts_indinavir_geometry.json")], candidate_tag=rec["candidate_tag"], parent_smiles=rec["parent_smiles"])


def checkpoint(label):
    """Snapshot current run only; download the zip before the session disappears."""
    import zipfile, tempfile
    root = session()
    dest = root.parent.parent / f"hiv_checkpoint_{root.name}.zip"
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".zip", delete=False) as f:
        tmp = Path(f.name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(root.rglob("*")):
                if p.is_file():
                    z.write(p, str(Path(root.name) / p.relative_to(root)))
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"CHECKPOINT [{label}]: {dest} — download from Kaggle Files/Output")
    return dest


def reuse_manifest(name, label, expected=None):
    """Reuse ONLY a sealed, unchanged, current-run result; never clear failure markers."""
    if (work() / "FAILED.json").exists():
        raise RuntimeError("A required stage failed; preserve the evidence and start a fresh run after correction")
    if not (work() / name).exists():
        return None
    m = verify(name)
    for key, value in (expected or {}).items():
        if m.get(key) != value:
            raise RuntimeError(f"{label}: manifest metadata mismatch for {key}")
    print(f"{label}: already completed and verified; skipping computation")
    return m
