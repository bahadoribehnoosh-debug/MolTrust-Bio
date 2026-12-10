# MolTrust-Bio Pipeline

**An auditable AI-driven molecular discovery and structural validation pipeline**

*Research prototype · Active development · Single-candidate proof of concept*

## Overview

MolTrust integrates AI-driven small-molecule generation with chemical screening, ADMET prediction, protein–ligand docking and structural diagnostics. Its distinguishing design feature is an evidence-tracking workflow that records diagnostic feedback, checks selected computational prerequisites and preserves the evidence behind its outputs. The aim is to distinguish successful computation from scientifically credible predictions, rather than rank molecules by docking score alone.

## Workflow

```mermaid
flowchart TD
    A["01 · Initialise and prepare AI model<br/>Run ID · seed · revision · numerical preflight"] --> B["02 · Generate one molecule<br/>LlaMole · SMILES and generation checks"]
    B --> C["03 · Chemical triage and 3D preparation<br/>RDKit · ETKDG retry · MMFF/UFF · OpenBabel"]
    C --> D["04 · Structural screening<br/>Substructure and pharmacophore diagnostics"]
    D --> E["05 · ADMET prediction<br/>ADMET-AI · flags and missing endpoints"]
    C --> F["Early diagnostic feedback<br/>RDKit · Prefilter · ADMET"]
    D --> F
    E --> F
    E --> G{"Early-stage verification passed?"}
    F -->|Diagnostic evidence| G
    G -->|Pass| H["06 · Prepare reference system<br/>1HSG · indinavir · reference-derived grid"]
    H --> I["07 · Redock positive control<br/>AutoDock Vina"]
    I --> J{"Reference score in range?<br/>-13 to -8 kcal/mol"}
    J -->|Pass| K["08 · Reference RMSD diagnostic<br/>Not a hard gate · seal control evidence"]
    K --> L["09 · Candidate docking<br/>Verify control evidence · same grid"]
    L --> M["10 · Structural assessment<br/>Contacts · clash checks · ASP25 geometry"]
    M --> N["11 · Exploratory variant comparison<br/>PDBFixer/OpenMM · WT/mutant x two ligands"]
    N --> O["12 · Final verification and report<br/>Identity · manifests · checkpoint ZIP"]
    G -->|Fail| X["Stop and review<br/>Preserve available evidence"]
    C -->|Triage or preparation failure| X
    J -->|Fail| X
    O -.-> P["Planned closed-loop optimisation<br/>Multiple candidates · feedback-guided regeneration"]
    P -.-> B
    classDef main fill:#e7f0f5,stroke:#466b82,color:#17354a;
    classDef feedback fill:#e9f5f1,stroke:#69a99f,color:#13665f;
    classDef gate fill:#eef2fb,stroke:#9ba9d0,color:#293b6c;
    classDef stop fill:#fff0ee,stroke:#d6a39c,color:#933e37;
    classDef future fill:#fff7e5,stroke:#be914c,color:#885d1d,stroke-dasharray:5 4;
    class A,B,C,D,E,H,I,K,L,M,N,O main;
    class F feedback;
    class G,J gate;
    class X stop;
    class P future;
```

Solid arrows show the implemented workflow and labelled diagnostic-evidence transfers; dashed arrows show the planned regeneration loop. The diagram groups technical steps for readability; individual exceptions are not all drawn. Feedback is recorded during each of the RDKit, prefilter and ADMET stages and checked before docking. Technical failures can stop earlier than shown; structural alerts and ADMET flags are diagnostic, not rejection criteria. If all configured ADMET endpoints are unassessed, the workflow stops.

**Reference control before candidate docking:** the HIV-1 protease pilot requires the indinavir redocking score to fall within the configured window (−13 to −8 kcal/mol). Only after this check passes does the code record RMSD and seal the control manifest. Candidate docking requires verification of that manifest and the early-feedback evidence. RMSD is diagnostic, not an additional numerical acceptance gate. This target-specific score window is a computational check, not evidence of biological validity.

| Stage | Implementation |
| --- | --- |
| Generation | LlaMole; selected technical checks and fallback-warning monitoring. |
| Early feedback | RDKit triage, structural alerts and ADMET-AI predictions; recorded stage status, configured thresholds and suggested review actions. |
| Docking | Open Babel preparation and AutoDock Vina; reference redocking, RMSD and candidate docking. |
| Structural assessment | Geometric contacts, catalytic-site proximity and exploratory variant modelling with PDBFixer and OpenMM. |
| Evidence tracking | Run identifiers, stage manifests, SHA-256 hashes and checkpoint archives. |

**Early diagnostic feedback is implemented and exercised:** `early_feedback.py` records RDKit, prefilter and ADMET stage outcomes, including failures or missing assessments when encountered. Recorded feedback, molecule identity and the early-feedback manifest are checked before docking. The current version does not automatically rewrite prompts or regenerate molecules.

## Recorded pilot results

One end-to-end Kaggle run using HIV-1 protease (PDB 1HSG) and indinavir as the reference ligand, recorded on 8 December 2026. Run ID: `afecfbc0820f40e3a0f8ed53ad591ce3`.

| Metric | Generated candidate | Indinavir |
| --- | ---: | ---: |
| Wild-type Vina score (kcal/mol) | −7.699 | −11.521 |
| Modelled variant Vina score (kcal/mol) | −7.785 | −11.251 |
| Residues within 4.5 Å | 23 | 30 |
| ASP25 geometric N/O proximity pairs | 0 | 4 |

Reference redocking RMSD: **0.444 Å** (45 matched heavy atoms; fixed-frame, not symmetry-corrected). The candidate passed RDKit triage but triggered one structural alert and four configured ADMET flags. Neither set of alerts was used as an exclusion gate in this exploratory run. Offline checks matched **66/66 manifest hash references**, covering 43 distinct files.

## Run or inspect

- Import the [Kaggle notebook](notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb), select a T4 ×2 GPU accelerator, enable Internet access, and run all cells in a fresh session. The styled notebook is a clean, output-free copy. The [original Fixed7 corrected source notebook](notebooks/hiv_pipeline_fixed7_corrected.ipynb) is retained for comparison; all 30 code cells match the styled copy. Both notebooks are output-free. The evidence directory contains the archived pilot outputs; the original executed Kaggle notebook with embedded cell outputs is not included.
- Inspect the [recorded evidence](evidence/) and [extracted source modules](src/moltrust/). The notebook is the execution entry point; the modules are provided for review, not as an independently validated package. A failed run is not automatically retried.
- From the repository root, verify the archived evidence offline with Python 3.9 or later:

```bash
python tools/verify_evidence.py
```

The verifier checks internal file consistency, not scientific accuracy or independently authenticated provenance. [Observed dependencies](requirements.txt) are not a complete environment lockfile.

## Scope and limitations

**Chemical validity versus chemical plausibility.** The generated candidate passed RDKit sanitisation but contains a protonated nitro representation, `[N+](=O)O`, with net formal charge +1. The structural prefilter flagged an N–O bond, but explicit charge and protonation plausibility checks are not yet implemented. ADMET predictions refer to the recorded input and docking to the prepared ligand.

This pilot does not establish binding affinity, inhibition, efficacy, safety or drug resistance. Geometric proximity is not proof of a hydrogen bond, and variant docking scores are uncalibrated. Receptor and ligand protonation have not been systematically harmonised or assessed. Generator provenance is not independently established; reproducibility across independent runs and generalisation to other targets remain to be evaluated.

## Research Direction

Future work will expand molecular generation and screening to larger candidate libraries, introduce automated closed-loop optimisation guided by diagnostic feedback, and strengthen chemical and structural validation.

This small-molecule research direction is informed by drug-discovery research associated with a patent application currently being finalised at Hull York Medical School.

We also aim to adapt the underlying reliability framework to protein–protein and antibody–antigen complexes, building on our recent [Journal of Biological Chemistry study of MYPT1–PKA interactions](https://doi.org/10.1016/j.jbc.2026.113792).

These research activities provide scientific context; they do not constitute validation data for MolTrust. The proposed extensions are not implemented in the current prototype.

## Author and attribution

**Behnoosh Bahadori Jahromi, PhD**

MolTrust integrates established third-party methods: [LlaMole](https://github.com/liugangcode/Llamole), [RDKit](https://www.rdkit.org/), [ADMET-AI](https://github.com/swansonk14/admet_ai), [Open Babel](https://openbabel.org/), [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina), [PDBFixer](https://github.com/openmm/pdbfixer) and [OpenMM](https://openmm.org/). The underlying algorithms remain attributable to their respective authors. Structural reference: [PDB 1HSG](https://www.rcsb.org/structure/1HSG).

## Acknowledgements
I gratefully acknowledge Dr Koorosh Aslansefat, Assistant Professor of Computer Science at the University of Hull, for his valuable technical guidance and constructive discussions during the development of MolTrust-Bio.

**Independent research software project. Research prototype under active development.
