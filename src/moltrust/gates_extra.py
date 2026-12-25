"""Optional structural and ADMET diagnostics for the single-candidate pilot.
The Asp25 N/O proximity proxy is geometry-only, not an inhibition test or hard gate.
No observed contact can establish binding mechanism, and absence of this proxy does not establish inactivity.
"""
 
from __future__ import annotations

import os
 
from pathlib import Path
 
import pandas as pd
 
WORK = Path(os.environ["HIV_ROUND_DIR"])
RES = WORK / "results"
 
 
# ----------------------------------------------------------------------
# 1  three more ADMET criteria
# ----------------------------------------------------------------------
# Column names are discovered rather than assumed: ADMET-AI's exact
# spelling varies between versions, and a Criterion naming a column that
# does not exist is silently skipped by evaluate(), which would look like
# a gate that passed.
 
WANTED = {
    # column candidates          worse_is  threshold  label
    ("CYP3A4_Veith",):           ("high", 0.5,  "CYP3A4 inhibition"),
    ("CYP3A4_Substrate_CarbonMangels",):
                                 ("high", 0.5,  "CYP3A4 substrate"),
    ("logP", "LogP", "clogp"):   ("high", 5.0,  "lipophilicity (Lipinski)"),
    ("molecular_weight", "MW", "mol_weight"):
                                 ("high", 500.0, "molecular weight (Lipinski)"),
}
 
 
def extra_criteria(df: pd.DataFrame, verbose: bool = True) -> list:
    """Build all expected criteria, using aliases when present; missing columns remain unassessed."""
    from admet_gate import Criterion
 
    out, absent = [], []
    for names, (worse, thr, label) in WANTED.items():
        hit = next((n for n in names if n in df.columns), None)
        if hit is None:
            absent.append(" / ".join(names))
            hit = names[0]
        out.append(Criterion(hit, worse, thr, label,
                             "threshold is a screening convention, not a "
                             "measurement"))
    if verbose:
        print(f"extra ADMET criteria: {len(out)} added")
        for c in out:
            print(f"   {c.column:<34} {c.worse_is:<5} {c.threshold:>7}  {c.label}")
        for a in absent:
            print(f"   NOT IN TABLE: {a}  (not assessed)")
    return out
 
 
def all_criteria(df: pd.DataFrame, verbose: bool = True) -> list:
    """The original CRITERIA plus the extras."""
    from admet_gate import CRITERIA
    return list(CRITERIA) + extra_criteria(df, verbose=verbose)
 
 
# ----------------------------------------------------------------------
# 2  catalogue-specific structural alerts
if __package__:
    from . import chemical_quality as quality
else:
    import chemical_quality as quality


def pains(smiles: list[str], verbose: bool = True) -> pd.DataFrame:
    """Report only PAINS matches. Use chemical_quality.alerts for all panels."""
    rows = []
    for smi in smiles:
        try:
            mol = quality.parse(smi)
        except ValueError:
            rows.append(dict(smiles=smi, parsed=False, flagged=None,
                             catalogs="", reason="unparseable"))
            continue
        hits = quality.alerts(mol)
        names = [name for name in quality.PAINS if hits[name]]
        rows.append(dict(smiles=smi, parsed=True, flagged=bool(names),
                         catalogs=",".join(names),
                         reason=" | ".join(rule for name in names for rule in hits[name])))
    df = pd.DataFrame(rows)
    if verbose:
        print(df.to_string(index=False))
    return df


# 3  pharmacophore ranking - a cheap stand-in for the dyad gate
# ----------------------------------------------------------------------
# The dyad gate below needs a docked pose, so it cannot save docking time.
# This can. Every approved protease inhibitor bridges the Asp25/Asp25'
# dyad with a NEUTRAL hydrogen-bond donor, almost always a secondary
# hydroxyl, which mimics the tetrahedral transition state. A carboxylic
# acid is deprotonated at pH 7.4 and approaches two aspartate carboxylates
# as a third anion, which is repulsive rather than binding.
#
# WHY THIS RANKS AND DOES NOT REJECT
#   "Must look like the known drugs" is a strong prior, and enforcing it
#   throws away any genuinely new chemistry the generator proposes - which
#   is the whole reason for using a generative model. So this returns an
#   ORDER, not a verdict: dock the molecules carrying the pharmacophore
#   first, and if budget remains, dock the rest. Cheap either way, and the
#   door stays open.
 
SMARTS = {
    "aliphatic_OH": "[CX4][OX2H]",
    "amide_NH":     "[NX3;H1,H2][CX3](=[OX1])",
    "carboxylate":  "[CX3](=[OX1])[OX2H1]",
}
 
 
def pharmacophore(smiles: list[str], verbose: bool = True) -> pd.DataFrame:
    """Flag the transition-state-mimic features, and the anionic liability."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
 
    pats = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(dict(smiles=smi, aliphatic_OH=False, amide_NH=False,
                             carboxylate=False, neutral_donor=False,
                             dock_priority=2))
            continue
        hit = {k: mol.HasSubstructMatch(p) for k, p in pats.items()}
        donor = hit["aliphatic_OH"] or hit["amide_NH"]
        # 0 best: has the mimic. 1: neither. 2: acid and no mimic.
        prio = 0 if donor else (2 if hit["carboxylate"] else 1)
        rows.append(dict(smiles=smi, **hit, neutral_donor=donor,
                         dock_priority=prio))
 
    df = pd.DataFrame(rows).sort_values(["dock_priority", "smiles"])
    if verbose:
        n = int(df["neutral_donor"].sum())
        print(f"pharmacophore: {n}/{len(df)} carry a neutral donor "
              f"(aliphatic OH or amide NH)")
        for _, r in df.iterrows():
            tag = {0: "dock first", 1: "dock later",
                   2: "dock last (acid, no mimic)"}[r["dock_priority"]]
            print(f"   [{tag:<26}] {r['smiles'][:50]}")
        print("   Ranking only. Nothing is removed - a new chemotype would "
              "not be thrown away.")
    return df
 
 
# ----------------------------------------------------------------------
# 4  structural diagnostics and optional exclusion
def prefilter(triage_df: pd.DataFrame,
              mw_max: float = 500.0,
              logp_max: float = 5.0,
              drop: bool = False,
              verbose: bool = True,
              sdf: Path | None = None) -> pd.DataFrame:
    """Screen successful triage rows. Only the legacy policy can exclude rows."""
    import json
    import math

    df = triage_df.copy()
    if "stage" in df:
        df = df[df["stage"] == "ok"].copy()
    if sdf is not None and len(df) != 1:
        raise ValueError("One triage SDF requires exactly one successful row")
    if df.empty:
        return df
    smis = df.get("parent_smiles", df["smiles"]).tolist()
    # Restore input order even for repeated parents and sorted priorities.
    ph = pharmacophore(smis, verbose=False).sort_index()
    df["dock_priority"] = ph["dock_priority"].tolist()
    df["neutral_donor"] = ph["neutral_donor"].tolist()
    records = []
    for _, row in df.iterrows():
        report = quality.assess(row["smiles"], row.get("parent_smiles"), sdf)
        hits = report["alerts"]
        pain_hits = [f"{name}: {rule}" for name in quality.PAINS for rule in hits[name]]
        reasons = []
        for field, threshold in (("mw", mw_max), ("logp", logp_max)):
            if field not in row:
                continue
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Nonfinite {field}")
            if row[field] > threshold:
                reasons.append(f"{field} {row[field]:g} > {threshold:g}")
        # Keep new WP1 warnings diagnostic even in legacy opt-in drop mode.
        exclusion = bool(drop and (reasons or pain_hits or hits["BRENK"]))
        reasons.extend(report["warnings"])
        records.append({
            "pains": bool(pain_hits), "pains_reason": " | ".join(pain_hits),
            "brenk": bool(hits["BRENK"]), "brenk_reason": " | ".join(hits["BRENK"]),
            "nih": bool(hits["NIH"]), "nih_reason": " | ".join(hits["NIH"]),
            "formal_charge": report["parent"]["formal_charge"],
            "prefilter_reason": "; ".join(reasons),
            "prefilter": "flagged" if reasons else "diagnostic_clear",
            "decision": "excluded" if exclusion else "retained",
            "quality_json": json.dumps(report, allow_nan=False),
        })
    for name in records[0]:
        df[name] = [record[name] for record in records]
    df = df.sort_values(["prefilter", "dock_priority"])
    if verbose:
        print(df[["prefilter", "decision", "prefilter_reason"]].to_string(index=False))
    return df[df["decision"] == "retained"] if drop else df


# 3  the catalytic dyad gate
# ----------------------------------------------------------------------
# Reads the contact table interactions.analyse() already produces. A pass
# needs an N/O..N/O pair inside the hydrogen-bond window to Asp25 of
# either chain - the same 2.5-3.5 A window interactions.py uses, so this
# adds no new distance convention.
 
DYAD = "ASP25"
 
 
def dyad(pose: Path, receptor: Path, verbose: bool = True) -> dict:
    """Does this pose satisfy the geometric N/O proximity proxy at the dyad?"""
    import interactions as I
 
    tbl = I.analyse(pose, receptor, verbose=False) \
        if "verbose" in I.analyse.__code__.co_varnames else \
        I.analyse(pose, receptor)
 
    rows = tbl[tbl["residue"].astype(str).str.upper() == DYAD]
    hb = int(rows["no_proximity_pairs"].sum()) if len(rows) else 0
    near = float(rows["min_dist"].min()) if len(rows) else float("nan")
    pair = rows.sort_values("min_dist")["closest_pair"].iloc[0] \
        if len(rows) else ""
    chains = sorted(rows["chain"].astype(str).unique().tolist()) if len(rows) \
        else []
 
    res = dict(pose=pose.name, no_proximity_pairs_to_dyad=hb, closest=near,
               closest_pair=pair, chains=chains, passes=hb >= 1)
    if verbose:
        print(f"catalytic dyad ({DYAD}) - {pose.name}")
        print(f"   N/O proximity pairs: {hb}")
        print(f"   closest approach within search cutoff: {near:.2f} A via {pair}" if pair else "   no dyad residue within contact cutoff")
        print(f"   chains in range : {', '.join(chains) or 'none'}")
        print(f"   verdict        : {'PASS' if res['passes'] else 'FAIL'}"
              f"  (>=1 geometric N/O pair required)")
        if not res["passes"] and pair:
            print(f"   note: the closest approach is {pair}, which is a "
                  f"contact; hydrogen bonding is not established")
    return res
 