"""Reinterpret the archived Fixed7 ADMET row without running the model or writing files."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/moltrust"))
from admet_interpretation import interpret

RUN_ID = "afecfbc0820f40e3a0f8ed53ad591ce3"


def main():
    run = ROOT / "evidence" / ("run_" + RUN_ID)
    folder = run / "round_01"
    manifest = json.loads((folder / "early_feedback_manifest.json").read_text())
    path = folder / "results/admet_ai.csv"
    if (manifest["run_id"] != RUN_ID or manifest["round_dir"] != folder.name
            or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"]["results/admet_ai.csv"]):
        raise ValueError("Archived ADMET identity or hash mismatch")
    version, = [line.split("==")[1] for line in (run / "packages_admet.txt").read_text().splitlines()
                if line.lower().replace("-", "_").startswith("admet_ai==")]
    df = pd.read_csv(path, keep_default_na=False, float_precision="round_trip")
    report = interpret(df, manifest["parent_smiles"], model_version=version,
                       run_id=RUN_ID, round_dir=folder.name)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
