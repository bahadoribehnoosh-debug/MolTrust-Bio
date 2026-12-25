# WP2 pharmacological interpretation

WP2 separates toxicology review, absorption and interaction signals, substrate context, calculated descriptors and data-quality problems. It produces no composite risk score, clinical recommendation or automatic molecular exclusion.

## Inspect the archived result

From the repository root, with pandas and RDKit available, run

```sh
python tools/verify_evidence.py
python tools/review_admet.py
```

The second command checks the archived ADMET CSV against its manifest, reads the recorded package version and prints a fresh JSON interpretation. No model download or archive edits are required. The extra RDKit descriptors use the local library version recorded in the report.

| Fixed7 observation | WP2 interpretation |
|---|---|
| hERG 0.604, AMES 0.880 and DILI 0.728 | Three predicted toxicology signals for experimental review |
| CYP3A4 substrate score 0.753 | Metabolic context. Substrate status alone cannot establish inhibition, a clinical interaction or toxicity. |
| Half-life −5.973 h | Outside the model metadata range. The raw prediction is retained and excluded from valid coverage. |
| 40 of 41 predictions and 11 of 11 descriptors within the checked domains | `flagged_incomplete`. Passing a range check provides no evidence of accuracy. |

These observations come from [stored predictions](../evidence/run_afecfbc0820f40e3a0f8ed53ad591ce3/round_01/results/admet_ai.csv). The [historical feedback](../evidence/run_afecfbc0820f40e3a0f8ed53ad591ce3/round_01/results/feedback_admet.json) remains unchanged. The four historical threshold crossings are reproducible, including the substrate result.

## Interpret new runs

Use the [styled notebook](../notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb) in a fresh session. The notebook requires ADMET-AI 2.0.1 and reports a version mismatch before inference. The WP1 chemical report and the triage parent must verify first.

| File under `results/` | Contents |
|---|---|
| `admet_ai.csv` | Original model row and reference percentiles |
| `admet_interpretation.json` | Versioned policy, molecule and run identity, 52 endpoint records, uncertainty, additional descriptors and coverage |
| `admet_endpoints.csv` | One row per expected field with units, valid range, threshold provenance, status and any value problem |
| `admet_extended.csv` | Original row plus summary columns for review, context, unavailable results and historical crossings |
| `feedback_admet.json` | Stage status, model version, policy and summary or failure details |

The early feedback manifest covers all five files. Reuse verifies their hashes, report identity, endpoint inventory, policy and summary agreement. The original notebook and archive retain the Fixed7 format. Consumers of the old `liabilities` and `admet_verdict` fields should use the distinct WP2 lists and `wp2_status`. Endpoint records now live in the interpretation report and long CSV. The legacy gate remains available separately.

### Endpoint dictionary and provenance

The [dictionary and policy](../src/moltrust/admet_interpretation.py) map all 41 model endpoints and 11 calculated properties in [ADMET-AI 2.0.1](https://pypi.org/project/admet-ai/2.0.1/). The release wheel's `admet_ai/resources/data/admet.csv` supplies task types and numeric domains. The [TDC ADME](https://tdcommons.ai/single_pred_tasks/adme/) and [TDC toxicity](https://tdcommons.ai/single_pred_tasks/tox/) descriptions explain the source tasks.

| Evidence | How to read it |
|---|---|
| Toxicity and assay activity | Distinguish hERG blockade, Ames mutagenicity and DILI labels from specific receptor and stress-response assays. Species and assays differ. |
| Absorption, transport and distribution | Interpret Caco-2, PAMPA, P-glycoprotein inhibition, brain penetration and protein binding individually. |
| Metabolism and elimination | CYP inhibition and substrate classification have separate roles. Hepatocyte and microsome clearance have different denominators. |
| Physicochemical context | Inspect MW, calculated logP, donors, acceptors, TPSA, Ro5 count and other calculated properties alongside charge, strict rotatable bonds, fraction sp³ and ring counts. These [RDKit descriptors](https://www.rdkit.org/docs/source/rdkit.Chem.rdMolDescriptors.html) describe properties beyond the four Ro5 comparisons. No universal Ro5 exclusion applies. |

The pilot supplies the ten comparisons below. They preserve historical conventions and have no validated clinical decision meaning. Equality never crosses a threshold.

| Numerical condition | WP2 role when crossed |
|---|---|
| hERG, AMES or DILI > 0.5 | Toxicology review |
| HIA_Hou < 0.5, Caco2_Wang < −6 or Solubility_AqSolDB < −6 | Absorption review |
| CYP3A4_Veith > 0.5 | Enzyme inhibition review |
| CYP3A4_Substrate_CarbonMangels > 0.5 | Substrate context |
| logP > 5 or molecular weight > 500 Da | Descriptor context |

Caco-2 units are labelled differently in the original gate and the package metadata. WP2 preserves the numerical model scale for historical comparison, with no unit conversion or absolute permeability claim. No new threshold is assigned to the remaining 42 fields. `reported` means a value is available without a review or context crossing. DrugBank percentiles describe relative position and never count as predictions or confidence intervals.

### Uncertainty and missingness

Classification scores do not estimate individual patient risk. Individual prediction intervals are unavailable, calibration for this use is unverified and the applicability domain remains unassessed. A model version identifies software, without independently authenticating the weights. WP1 charge, tautomer and stereochemistry warnings remain relevant to the specific input used.

Missing columns and blank values are distinguished from invalid numeric data, nonfinite results, impossible counts and range violations. The raw CSV retains the original output. Finite out-of-range values are also visible in the report. Missing and invalid fields never cross a threshold. Unknown columns are listed without classification.

`flagged` indicates at least one review signal. `diagnostic_clear` indicates complete coverage with no review signals under this policy. Either can include context findings. With unavailable fields, these become `flagged_incomplete` or `incomplete`. When zero valid model predictions remain, the notebook records `not_assessed` and stops even if calculated properties are present. Calculation errors and identity failures also stop the run.

## Reproduce the tests

Use the [WP1 test environment](chemical-quality.md#test-wp1) with Open Babel for the offline suite.

```sh
python -m unittest discover -s tests -v
```

For the additional model test, use an isolated Python 3.11 environment with CPU PyTorch 2.8.0, RDKit 2026.9.2, pandas 2.3.3, NumPy 2.1.3, Open Babel, Chemprop 2.3.1, scikit-learn 1.6.1 and ADMET-AI 2.0.1.

```sh
CUDA_VISIBLE_DEVICES="" WP2_LIVE=1 python -m unittest discover -s tests -v
```

The real-model test compares all 52 field names and bounds to the installed package and checks both classification and regression types. It runs the WP1 and WP2 notebook stages with anisole, then compares its 41 predictions to a paired run with ethanol. The tolerances are relative 0.0001 and absolute 0.00001. This checks the single-row inference path, including environments where Chemprop prints a last-batch warning. It does not evaluate model accuracy or run generation, docking or the full Kaggle experiment.
