"""WP1 diagnostics for a submitted structure and its recorded triage parent.

All indices refer to the parsed input for that record, starting at zero.
No computationally suggested alternative replaces the submitted molecule.
"""
from functools import lru_cache

from rdkit import Chem, rdBase
from rdkit.Chem import FilterCatalog
from rdkit.Chem.MolStandardize import rdMolStandardize

PAINS = ("PAINS_A", "PAINS_B", "PAINS_C")
CATALOGS = (*PAINS, "BRENK", "NIH")
PROTONATED_NITRO = Chem.MolFromSmarts("[N+](=O)[O;H1;+0]")
TAUTOMER_LIMIT = 32


def parse(smiles):
    """Raise for unusable input so it cannot produce a clean screen."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Missing SMILES")
    params = Chem.SmilesParserParams()
    params.parseName = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None or not mol.GetNumHeavyAtoms() or any(
        atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()
    ):
        raise ValueError("Invalid or incomplete molecular structure")
    return mol


def standard_parent(mol):
    """The pilot's original triage policy, shared with the identity check."""
    fragment = rdMolStandardize.LargestFragmentChooser().choose(mol)
    return rdMolStandardize.Uncharger().uncharge(fragment)


@lru_cache(maxsize=None)
def _catalog(name):
    params = FilterCatalog.FilterCatalogParams()
    enum = getattr(params.FilterCatalogs, name, None)
    if enum is None or not params.AddCatalog(enum):
        raise RuntimeError(f"Required RDKit catalogue unavailable: {name}")
    catalog = FilterCatalog.FilterCatalog(params)
    if not catalog.GetNumEntries():
        raise RuntimeError(f"Empty RDKit catalogue: {name}")
    return catalog


def alerts(mol):
    """Preserve every matched rule under its source catalogue."""
    return {
        name: sorted(match.GetDescription() for match in _catalog(name).GetMatches(mol))
        for name in CATALOGS
    }


def describe(mol):
    return {
        "canonical_isomeric_smiles": Chem.MolToSmiles(mol),
        "fragment_count": len(Chem.GetMolFrags(mol)),
        "formal_charge": Chem.GetFormalCharge(mol),
        "charged_atoms": [
            {"index": a.GetIdx(), "element": a.GetSymbol(), "charge": a.GetFormalCharge()}
            for a in mol.GetAtoms() if a.GetFormalCharge()
        ],
        "protonated_nitro": mol.HasSubstructMatch(PROTONATED_NITRO),
        "stereo": [
            {"type": str(s.type), "index": s.centeredOn, "assignment": str(s.specified)}
            for s in Chem.FindPotentialStereo(mol)
        ],
    }


def check_sdf(parent, path):
    """Verify one prepared structure, allowing 3D assignment at unspecified sites."""
    supplier = Chem.SDMolSupplier(str(path))
    if len(supplier) != 1 or (prepared := supplier[0]) is None:
        raise ValueError("Expected one readable triage SDF molecule")
    expected = Chem.MolToSmiles(parent)
    observed = Chem.MolToSmiles(prepared)
    if observed == expected:
        return {"status": "match", "smiles": observed}
    copies = [Chem.Mol(m) for m in (parent, prepared)]
    for mol in copies:
        Chem.RemoveStereochemistry(mol)
    if (Chem.MolToSmiles(copies[0]) != Chem.MolToSmiles(copies[1])
            or not prepared.HasSubstructMatch(parent, useChirality=True)
            or not any(s.specified != Chem.StereoSpecified.Specified
                       for s in Chem.FindPotentialStereo(parent))):
        raise ValueError("Triage SDF identity or assigned stereochemistry mismatch")
    return {"status": "stereo_added_in_preparation", "smiles": observed}


def assess(smiles, parent_smiles=None, sdf=None):
    """Return JSON-ready evidence. A failed check raises instead of silently passing."""
    source = parse(smiles)
    parent = standard_parent(source)
    if parent_smiles is not None:
        recorded = parse(parent_smiles)
        if Chem.MolToSmiles(parent) != Chem.MolToSmiles(recorded):
            raise ValueError("Recorded parent identity mismatch")
        parent = recorded

    original, current = describe(source), describe(parent)
    prepared = check_sdf(parent, sdf) if sdf is not None else {"status": "not_assessed"}
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(TAUTOMER_LIMIT)
    result = enumerator.Enumerate(parent)
    if not len(result):
        raise RuntimeError("Tautomer enumeration returned no structures")
    matches = alerts(parent)
    warnings = []
    if original["canonical_isomeric_smiles"] != current["canonical_isomeric_smiles"]:
        warnings.append("parent_changed")
    if original["formal_charge"] != current["formal_charge"]:
        warnings.append("charge_changed")
    if current["formal_charge"]:
        warnings.append("charged_parent")
    if original["protonated_nitro"] or current["protonated_nitro"]:
        warnings.append("protonated_nitro")
    if any(s["assignment"] != "Specified" for s in current["stereo"]):
        warnings.append("unassigned_stereo")
    if prepared["status"] == "stereo_added_in_preparation":
        warnings.append(prepared["status"])
    if len(result) > 1:
        warnings.append("multiple_tautomers")
    if str(result.status) != "Completed":
        warnings.append("tautomer_search_incomplete")
    warnings.extend(name for name, rules in matches.items() if rules)
    return {
        "schema_version": 1, "rdkit_version": rdBase.rdkitVersion,
        "generated_smiles": smiles, "parent_smiles": parent_smiles or Chem.MolToSmiles(parent),
        "input": original, "parent": current, "triage_sdf": prepared,
        "protonation_at_ph": "not_assessed",
        "tautomers": {"count": len(result), "limit": TAUTOMER_LIMIT, "status": str(result.status)},
        "alerts": matches, "warnings": warnings,
        "status": "flagged" if warnings else "diagnostic_clear",
    }
