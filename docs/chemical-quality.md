# WP1 chemical quality audit

A reviewer can now answer three questions about a single submitted structure.

1. What changed when triage selected and uncharged the parent?
2. Which RDKit catalogues matched, and which chemical representations need review?
3. Did a warning, an exclusion or a failed calculation occur?

The [styled notebook](../notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb) writes the [quality module](../src/moltrust/chemical_quality.py) alongside the other modules in Kaggle. Use a fresh run for WP1. The original notebook and the evidence under `evidence/` retain their historical semantics.

## Read the evidence

| New-run artifact | Interpretation |
|---|---|
| `results/chemical_quality.json` | Input and parent records, SDF identity, RDKit version, catalogue matches, quality warnings and prefilter decision |
| `results/prefilter.csv` | Separate PAINS, BRENK and NIH fields and reasons, parent formal charge, diagnostic status and disposition |
| `results/feedback_prefilter.json` | Stage status, decision and review action, or details of a calculation failure |
| `prefilter_complete.json` | File hashes for the report, feedback, prefilter table, earlier RDKit manifest and triage SDF/PDBQT files |

The early feedback manifest also includes the report and prefilter manifest. The notebook verifies WP1 artifacts before using the early-stage evidence. The checks bind the report to the current run, round, generated SMILES and triage parent. Hashes check consistency within the archive. They do not authenticate its origin.

### Status and decision

- `status` in the quality report summarizes chemistry warnings. `prefilter` also includes the existing molecular weight and logP comparisons. Either field can be `diagnostic_clear` or `flagged`.
- `decision=retained` means the row continued. The notebook uses `drop=False`. A flagged molecule remains visible.
- In the optional Python API, `drop=True` excludes rows on the existing MW, logP, PAINS or BRENK criteria. Verbose output shows the disposition before filtering. The new NIH, charge, stereo and tautomer diagnostics alone never remove a row.
- Triage records `rejected` for invalid structures or other existing exclusion rules and `preparation_failed` for failed preparation. A failed catalogue calculation or identity check raises an error and records `calculation_failed` in the prefilter stage. A failed stage stops the run.

### Chemical scope

The original largest-fragment and uncharging operations are unchanged. The report preserves both representations, their net formal charges and each charged atom. Indices start at zero in the corresponding parsed input or parent. Potential stereoelements use atom or bond indices according to their type. Unassigned sites trigger review. The SDF check compares one prepared molecule to the parent, including specified stereochemistry. A new stereochemical assignment at a previously unspecified site is recorded separately. This check covers the triage SDF. PDBQT files receive integrity checks only.

The protonated nitro pattern is a targeted review flag. It leaves the submitted structure intact. No pKa calculation, pH-specific protonation model or prediction of a dominant tautomer is performed. RDKit enumerates up to 32 tautomer representations. An incomplete search is flagged and the count may be a lower bound. Multiple representations do not imply appreciable populations.

Each of PAINS A/B/C, BRENK and NIH retains all matching rule descriptions on the parent. A catalogue match alone establishes neither assay interference nor toxicity. A clear screen only describes these checks.

## Recheck the pilot offline

From the repository root, with RDKit and pandas installed, run the following command. It reads the historical inputs without modifying the archive.

```sh
PYTHONPATH=src/moltrust python - <<'PY'
import json
from pathlib import Path
from chemical_quality import assess

root = Path("evidence/run_afecfbc0820f40e3a0f8ed53ad591ce3/round_01")
smiles = json.loads((root / "llamole_outputs.json").read_text())["generated"][0]["smiles"]
parent = json.loads((root / "triage_manifest.json").read_text())["parent_smiles"]
print(json.dumps(assess(smiles, parent, root / "triage/lig000.sdf"), indent=2))
PY
```

With RDKit 2026.09.2 the archived parent has formal charge +1, the protonated nitro flag and two enumerated tautomers. The triage SDF matches. BRENK reports `Oxygen-nitrogen_single_bond`. PAINS A/B/C and NIH have no matches. The old CSV pooled BRENK and PAINS under `pains` and labelled a retained warning `reject`. WP1 reports `flagged` and `retained` for this example. This is a retrospective check of stored structures.

## Test WP1

Use an isolated Python 3.11 environment with RDKit 2026.9.2, pandas 2.3.3, NumPy 2.1.3 and the Open Babel executable on PATH. The optional Open Babel wheel below supplies the executable for local testing.

```sh
python -m pip install rdkit==2026.9.2 pandas==2.3.3 numpy==2.1.3 openbabel-wheel==3.1.1.23
python -m unittest discover -s tests -v
python tools/verify_evidence.py
```

The tests check notebook/source agreement, molecular examples, saved pilot inputs, stage failures, report reuse and modified evidence. Integration tests run the notebook's triage and prefilter cells in temporary directories. The ADMET interface receives synthetic output. Tests that require Open Babel explicitly skip if it is missing. This suite does not run LlaMole, ADMET-AI inference, docking or the full Kaggle notebook.
