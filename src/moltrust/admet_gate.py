"""
ADMET gate: turn predicted liabilities into a pass/fail decision, optionally.

WHY THERE IS A SWITCH
  Every value here is a model prediction with its own error. Discarding a
  molecule at 0.51 while keeping one at 0.49 is a decision made inside the
  model's noise. With a hundred candidates that is an acceptable price for
  cutting the list down; with one candidate it throws away the only thing
  you have.

  So the gate flags by default and discards only when asked:

      evaluate(df)                    -> flags, nothing removed
      evaluate(df, hard_gate=True)    -> failures removed, with reasons

  Whichever you use, say so in the write-up. A filtered set and a flagged
  set support different claims.

THRESHOLDS
  These are conventional screening cut-offs, not measurements, and they are
  stated here so a reader can disagree with a specific number rather than
  with an invisible one. Adjust them deliberately, not to make a molecule
  pass.
"""

from __future__ import annotations

import os

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import math

RES = Path(os.environ["HIV_ROUND_DIR"]) / "results"


@dataclass(frozen=True)
class Criterion:
    column: str
    worse_is: str          # "high" or "low"
    threshold: float
    label: str
    note: str


# Classification endpoints are probabilities in 0-1. Regression endpoints
# carry their own units, given in the note.
CRITERIA = [
    Criterion("hERG", "high", 0.5, "cardiac (hERG) blockade",
              "probability; hERG block underlies QT prolongation and has "
              "withdrawn drugs from market"),
    Criterion("AMES", "high", 0.5, "mutagenicity",
              "probability of a positive Ames test"),
    Criterion("DILI", "high", 0.5, "drug-induced liver injury",
              "probability"),
    Criterion("HIA_Hou", "low", 0.5, "intestinal absorption",
              "probability of high human intestinal absorption; low is bad "
              "for an oral drug"),
    Criterion("Caco2_Wang", "low", -6.0, "cell permeability",
              "log cm/s; more negative is less permeable"),
    Criterion("Solubility_AqSolDB", "low", -6.0, "aqueous solubility",
              "log mol/L; below about -6 is poorly soluble"),
]


def evaluate(admet: pd.DataFrame,
             hard_gate: bool = False,
             criteria: list[Criterion] = None,
             verbose: bool = True) -> pd.DataFrame:
    """
    Add a liability count and a verdict to an ADMET table.

    Returns the frame with three new columns: n_liabilities, liabilities
    (a readable list) and admet_verdict. With hard_gate=True the failing
    rows are dropped, and the function raises if that empties the set -
    silently returning nothing would look like a clean screen.
    """
    criteria = CRITERIA if criteria is None else criteria
    df = admet.copy()
    if not criteria or df.empty:
        raise ValueError("No criteria or molecules to assess")
    flags, missing = [], []
    for _, row in df.iterrows():
        hit, absent = [], []
        for c in criteria:
            v = pd.to_numeric(row.get(c.column), errors="coerce")
            if pd.isna(v) or not math.isfinite(float(v)):
                absent.append(c.column)
                continue
            bad = v > c.threshold if c.worse_is == "high" else v < c.threshold
            if bad:
                hit.append(f"{c.label} ({c.column}={v:.2f})")
        flags.append(hit); missing.append(absent)
    df["liabilities"] = ["; ".join(f) for f in flags]
    df["n_liabilities"] = [len(f) for f in flags]
    df["missing_criteria"] = ["; ".join(m) for m in missing]
    df["n_unassessed"] = [len(m) for m in missing]
    df["admet_verdict"] = ["flagged" if f else "not_assessed" if m else "pass" for f,m in zip(flags,missing)]
    if verbose:
        print("ADMET screening predictions; hard_gate=", hard_gate)
        print(df[["smiles", "n_liabilities", "n_unassessed", "admet_verdict", "missing_criteria"]].to_string(index=False))
    if hard_gate:
        df = df[df.admet_verdict == "pass"].copy()
        if df.empty:
            raise RuntimeError("No fully assessed molecule passed the ADMET gate")
    return df



def apply_to_file(path: Path = RES / "admet_ai.csv",
                  hard_gate: bool = False) -> pd.DataFrame:
    """Convenience: read the ADMET CSV, gate it, write the result back."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run ADMET-AI first")
    out = evaluate(pd.read_csv(path), hard_gate=hard_gate)
    dst = RES / "admet_gated.csv"
    out.to_csv(dst, index=False)
    print(f"\nwritten to {dst}")
    return out