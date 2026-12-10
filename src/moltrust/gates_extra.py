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
# 2  substructure filter
# ----------------------------------------------------------------------
# At n=1 this is theatre. At n=100 the generator will produce Michael
# acceptors, quinones and nitro aromatics, and without this they reach
# docking and score well, because Vina does not know what a liability is.
 
CATALOGS = ("PAINS_A", "PAINS_B", "PAINS_C", "BRENK")
 
 
def pains(smiles: list[str], verbose: bool = True) -> pd.DataFrame:
    """One row per molecule: which catalogues matched, and the first reason."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import FilterCatalog
    RDLogger.DisableLog("rdApp.*")
 
    cats = {}
    for name in CATALOGS:
        enum = getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, name,
                       None)
        if enum is None:
            continue
        p = FilterCatalog.FilterCatalogParams()
        p.AddCatalog(enum)
        cats[name] = FilterCatalog.FilterCatalog(p)
 
    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append(dict(smiles=smi, parsed=False, flagged=True,
                             catalogs="", reason="unparseable"))
            continue
        hits, reason = [], ""
        for name, cat in cats.items():
            m = cat.GetFirstMatch(mol)
            if m is not None:
                hits.append(name)
                reason = reason or m.GetDescription()
        rows.append(dict(smiles=smi, parsed=True, flagged=bool(hits),
                         catalogs=",".join(hits), reason=reason))
 
    df = pd.DataFrame(rows)
    if verbose:
        n = int(df["flagged"].sum())
        print(f"substructure filter: {n}/{len(df)} flagged "
              f"({', '.join(cats) or 'no catalogue loaded'})")
        for _, r in df[df["flagged"]].iterrows():
            print(f"   {r['smiles'][:52]:<52} {r['catalogs']}  {r['reason']}")
    return df
 
 
# ----------------------------------------------------------------------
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
# 4  early structural reject, before docking
# ----------------------------------------------------------------------
# Order matters: Lipinski and PAINS cost microseconds, docking costs about
# two minutes. At n=100 every molecule that reaches Vina and should not
# have cost three hours of the budget.
 
def prefilter(triage_df: pd.DataFrame,
              mw_max: float = 500.0,
              logp_max: float = 5.0,
              drop: bool = False,
              verbose: bool = True) -> pd.DataFrame:
    """Apply Lipinski and the substructure filter to the triage table."""
    df = triage_df.copy()
    df = df[df["stage"] == "ok"].copy() if "stage" in df.columns else df
 
    smi_col = "parent_smiles" if "parent_smiles" in df.columns else "smiles"
    smis = df[smi_col].tolist()
 
    p = pains(smis, verbose=False).set_index("smiles")
    ph = pharmacophore(smis, verbose=False).set_index("smiles")
 
    df["pains"] = [bool(p.loc[s, "flagged"]) for s in smis]
    df["pains_reason"] = [str(p.loc[s, "reason"]) for s in smis]
    df["dock_priority"] = [int(ph.loc[s, "dock_priority"]) for s in smis]
    df["neutral_donor"] = [bool(ph.loc[s, "neutral_donor"]) for s in smis]
 
    reasons = []
    for _, r in df.iterrows():
        why = []
        if "mw" in df.columns and r["mw"] > mw_max:
            why.append(f"MW {r['mw']:.0f} > {mw_max:.0f}")
        if "logp" in df.columns and r["logp"] > logp_max:
            why.append(f"logP {r['logp']:.2f} > {logp_max:.1f}")
        if r["pains"]:
            why.append(f"substructure: {r['pains_reason'][:40]}")
        reasons.append("; ".join(why))
    df["prefilter_reason"] = reasons
    df["prefilter"] = ["reject" if x else "pass" for x in reasons]
 
    df = df.sort_values(["prefilter", "dock_priority"])
 
    if verbose:
        n_rej = int((df["prefilter"] == "reject").sum())
        print("=" * 66)
        print(f"PREFILTER  {len(df) - n_rej}/{len(df)} would reach docking")
        print(f"           Lipinski MW<={mw_max:.0f} logP<={logp_max:.1f}, "
              f"plus the substructure filter")
        print("=" * 66)
        for _, r in df.iterrows():
            mark = "REJECT" if r["prefilter"] == "reject" else \
                   ["1st", "2nd", "3rd"][r["dock_priority"]]
            print(f"  {mark:<7} {r[smi_col][:46]:<46} "
                  f"{r.get('mw', float('nan')):>6.1f} "
                  f"{r.get('logp', float('nan')):>5.2f}")
            if r["prefilter_reason"]:
                print(f"          -> {r['prefilter_reason']}")
        print()
        print(f"  docking saved: {n_rej} x ~2 min = ~{n_rej * 2} min")
        print("  Order within 'pass' is the pharmacophore ranking, not a gate.")
 
    return df[df["prefilter"] == "pass"] if drop else df
 
 
# ----------------------------------------------------------------------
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
 