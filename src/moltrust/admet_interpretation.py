"""WP2 evidence reporting for the ADMET-AI 2.0.1 output schema.

See docs/admet-interpretation.md for units, attribution and policy scope.
The ten Fixed7 comparisons are retained for audit only.
"""
from dataclasses import dataclass
import math
from numbers import Real

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors as descriptors

POLICY = "wp2-v1"
MODEL_VERSION = "2.0.1"
SCHEMA = "admet-ai==" + MODEL_VERSION
PILOT = "Fixed7/afecfbc0820f40e3a0f8ed53ad591ce3/results/feedback_admet.json"


@dataclass(frozen=True)
class Endpoint:
    label: str
    domain: str
    kind: str = "classification"
    unit: str = "class score"
    minimum: float | None = 0
    maximum: float | None = 1


def regression(label, domain, unit, low=None, high=None):
    return Endpoint(label, domain, "regression", unit, low, high)


def descriptor(label, unit="count", low=0, high=None):
    return Endpoint(label, "physicochemical", "descriptor", unit, low, high)


# Names and numeric domains follow resources/data/admet.csv in ADMET-AI 2.0.1.
# WP2 groups by interpretation. No extra cutoffs are inferred from the categories.
ENDPOINTS = {
    "hERG": Endpoint("hERG channel blockade", "toxicity"),
    "AMES": Endpoint("Ames mutagenicity", "toxicity"),
    "DILI": Endpoint("Drug-induced liver injury", "toxicity"),
    "ClinTox": Endpoint("Clinical toxicity dataset label", "toxicity"),
    "Carcinogens_Lagunin": Endpoint("Rodent carcinogenicity", "toxicity"),
    "Skin_Reaction": Endpoint("Mouse skin reaction", "toxicity"),
    "LD50_Zhu": regression("Rat acute toxicity", "toxicity", "log(1/(mol/kg))"),
    "HIA_Hou": Endpoint("Intestinal absorption", "absorption"),
    "Bioavailability_Ma": Endpoint("Oral bioavailability", "absorption"),
    "PAMPA_NCATS": Endpoint("Artificial membrane permeability", "absorption"),
    "Caco2_Wang": regression("Caco-2 permeability", "absorption", "model log scale"),
    "Solubility_AqSolDB": regression("Aqueous solubility", "absorption", "log(mol/L)"),
    "Lipophilicity_AstraZeneca": regression("Lipophilicity", "absorption", "log ratio"),
    "HydrationFreeEnergy_FreeSolv": regression("Hydration free energy", "absorption", "kcal/mol"),
    "Pgp_Broccatelli": Endpoint("P-glycoprotein inhibition", "transport"),
    "BBB_Martins": Endpoint("Blood-brain barrier penetration", "distribution"),
    "PPBR_AZ": regression("Plasma protein binding", "distribution", "%", 0, 100),
    "VDss_Lombardo": regression("Steady-state volume of distribution", "distribution", "L/kg", 0),
    "Half_Life_Obach": regression("Half-life", "elimination", "h", 0),
    "Clearance_Hepatocyte_AZ": regression("Hepatocyte clearance", "elimination", "µL/min/10^6 cells", 0),
    "Clearance_Microsome_AZ": regression("Microsomal clearance", "elimination", "µL/min/mg", 0),
    **{f"CYP{x}_Veith": Endpoint(f"CYP{x} inhibition", "enzyme_inhibition")
       for x in ("1A2", "2C19", "2C9", "2D6", "3A4")},
    **{f"CYP{x}_Substrate_CarbonMangels": Endpoint(f"CYP{x} substrate", "enzyme_substrate")
       for x in ("2C9", "2D6", "3A4")},
    **{key: Endpoint(label, "assay_activity") for key, label in {
        "NR-AR": "Androgen receptor", "NR-AR-LBD": "Androgen receptor binding domain",
        "NR-AhR": "Aryl hydrocarbon receptor", "NR-Aromatase": "Aromatase",
        "NR-ER": "Estrogen receptor", "NR-ER-LBD": "Estrogen receptor binding domain",
        "NR-PPAR-gamma": "PPAR gamma", "SR-ARE": "Antioxidant response element",
        "SR-ATAD5": "ATAD5", "SR-HSE": "Heat shock response",
        "SR-MMP": "Mitochondrial membrane potential", "SR-p53": "p53",
    }.items()},
    "molecular_weight": descriptor("Molecular weight", "Da"),
    "logP": descriptor("Calculated logP", "log ratio", None),
    "hydrogen_bond_acceptors": descriptor("Hydrogen bond acceptors"),
    "hydrogen_bond_donors": descriptor("Hydrogen bond donors"),
    "Lipinski": descriptor("Ro5 criteria satisfied", "count", 0, 4),
    "QED": descriptor("Quantitative estimate of drug-likeness", "index", 0, 1),
    "stereo_centers": descriptor("Stereo centres"),
    "tpsa": descriptor("Topological polar surface area", "Å²"),
    **{f"{name}_alert": descriptor(f"{name} matches") for name in ("PAINS", "BRENK", "NIH")},
}

ALIASES = {"logP": ("LogP", "clogp"), "molecular_weight": ("MW", "mol_weight")}
# Strict numerical comparisons reproduce the pilot. The last field describes
# the meaning of a crossing. Only the first three are toxicology review flags.
RULES = {
    "hERG": (">", 0.5, "toxicity_review"),
    "AMES": (">", 0.5, "toxicity_review"),
    "DILI": (">", 0.5, "toxicity_review"),
    "HIA_Hou": ("<", 0.5, "absorption_review"),
    "Caco2_Wang": ("<", -6.0, "absorption_review"),
    "Solubility_AqSolDB": ("<", -6.0, "absorption_review"),
    "CYP3A4_Veith": (">", 0.5, "inhibition_review"),
    "CYP3A4_Substrate_CarbonMangels": (">", 0.5, "substrate_context"),
    "logP": (">", 5.0, "descriptor_context"),
    "molecular_weight": (">", 500.0, "descriptor_context"),
}


def read_value(raw, spec):
    if raw is None or raw is pd.NA or (isinstance(raw, str) and not raw.strip()):
        return None, "missing_value"
    if isinstance(raw, bool) or not isinstance(raw, (str, Real)):
        return None, "nonnumeric"
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, "nonnumeric"
    if not math.isfinite(value):
        return None, "nonfinite"
    if ((spec.minimum is not None and value < spec.minimum)
            or (spec.maximum is not None and value > spec.maximum)):
        return value, "out_of_range"
    if spec.unit == "count" and not value.is_integer():
        return value, "noninteger_count"
    return value, None


def interpret_endpoint(row, key):
    spec = ENDPOINTS[key]
    columns = [k for k in (key, *ALIASES.get(key, ())) if k in row]
    if len(columns) > 1:
        raise ValueError(f"Ambiguous columns for {key}: {columns}")
    column = columns[0] if columns else None
    value, issue = read_value(row[column], spec) if column else (None, "missing_column")
    op, threshold, role = RULES.get(key, (None, None, None))
    crossed = None
    status = "reported"
    if issue:
        status = "missing" if issue.startswith("missing") else "invalid"
    elif op:
        crossed = value > threshold if op == ">" else value < threshold
        if crossed:
            status = role
    return dict(endpoint=key, source_column=column, label=spec.label, domain=spec.domain,
                kind=spec.kind, unit=spec.unit, value=value, issue=issue, status=status,
                minimum=spec.minimum, maximum=spec.maximum,
                operator=op, threshold=threshold, threshold_source=PILOT if op else None,
                threshold_role=role, pilot_crossed=crossed)


def describe_parent(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumHeavyAtoms():
        raise ValueError("Invalid parent for WP2 descriptor context")
    return {
        "rdkit_version": rdBase.rdkitVersion,
        "rotatable_bonds_strict": descriptors.CalcNumRotatableBonds(
            mol, descriptors.NumRotatableBondsOptions.Strict),
        "fraction_csp3": descriptors.CalcFractionCSP3(mol),
        "ring_count": descriptors.CalcNumRings(mol),
        "aromatic_ring_count": descriptors.CalcNumAromaticRings(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
    }


def interpret(df, parent, *, model_version, run_id, round_dir):
    """Build a strict JSON report for one identity-bound prediction row."""
    if len(df) != 1 or df.columns.has_duplicates or "smiles" not in df:
        raise ValueError("Expected one ADMET row with unique columns and smiles")
    row = df.iloc[0]
    if not isinstance(parent, str) or not isinstance(row.smiles, str) or row.smiles != parent:
        raise ValueError("ADMET parent mismatch")
    if model_version != MODEL_VERSION:
        raise ValueError(f"Unsupported ADMET-AI version {model_version}, expected 2.0.1")
    endpoints = [interpret_endpoint(row, key) for key in ENDPOINTS]
    def names(condition):
        return [e["endpoint"] for e in endpoints if condition(e)]
    valid = [e for e in endpoints if not e["issue"]]
    available = sum(e["kind"] != "descriptor" for e in valid)
    reviews = names(lambda e: e["status"].endswith("_review"))
    incomplete = len(valid) != len(endpoints)
    status = ("not_assessed" if not available else
              "flagged_incomplete" if reviews and incomplete else
              "flagged" if reviews else "incomplete" if incomplete else "diagnostic_clear")
    recognized = {e["source_column"] for e in endpoints}
    extra = [key for key in df.columns if key != "smiles" and key not in recognized]
    return {
        "schema_version": 1, "policy": POLICY, "source_schema": SCHEMA,
        "model_version": model_version, "run_id": run_id, "round_dir": round_dir,
        "parent_smiles": parent, "status": status, "hard_gate": False,
        "summary": {
            "valid_predictions": available, "expected_predictions": sum(
                e["kind"] != "descriptor" for e in endpoints),
            "valid_descriptors": len(valid) - available,
            "missing": names(lambda e: e["status"] == "missing"),
            "invalid": names(lambda e: e["status"] == "invalid"),
            "review": reviews,
            "context": names(lambda e: e["status"].endswith("_context")),
            "pilot_crossings": names(lambda e: e["pilot_crossed"]),
        },
        "uncertainty": {
            "individual_intervals": "unavailable",
            "calibration_for_this_use": "unverified",
            "applicability_domain": "not_assessed",
            "interpretation": "Model scores do not estimate individual clinical risk.",
        },
        "additional_descriptors": describe_parent(parent),
        "reference_percentiles": [k for k in extra if k.endswith("_percentile")],
        "unmapped_columns": [k for k in extra if not k.endswith("_percentile")],
        "endpoints": endpoints,
    }


def tables(df, report):
    """Keep raw predictions intact. Write a summary and a separate long table."""
    summary = report["summary"]
    extended = df.assign(wp2_status=report["status"],
                         valid_predictions=summary["valid_predictions"],
                         **{key: " | ".join(summary[key]) for key in
                            ("review", "context", "missing", "invalid", "pilot_crossings")})
    detail = pd.DataFrame(report["endpoints"])
    for key in ("run_id", "round_dir", "parent_smiles"):
        detail[key] = report[key]
    return extended, detail
