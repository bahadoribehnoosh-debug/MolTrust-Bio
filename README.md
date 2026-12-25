# MolTrust-Bio Pipeline

**An auditable AI-driven molecular discovery and structural validation pipeline**

*Research prototype · Active development · Single-candidate proof of concept*

## Overview

MolTrust integrates AI-driven small-molecule generation with chemical screening, ADMET prediction, protein–ligand docking and structural diagnostics. Its distinguishing design feature is an evidence-tracking workflow that records diagnostic feedback, checks selected computational prerequisites and preserves the evidence behind its outputs. The aim is to distinguish successful computation from scientifically credible predictions, rather than rank molecules by docking score alone.

## WP1 chemical quality audit

The [WP1 guide](docs/chemical-quality.md) explains how to inspect formal charge, stereochemistry, tautomer uncertainty, individual PAINS/BRENK/NIH matches and the triage SDF identity. New runs separate diagnostic findings from the decision to retain a molecule. The archived pilot predates WP1 and remains unchanged.

## WP2 pharmacological interpretation

The [WP2 guide](docs/admet-interpretation.md) explains how to review 41 predictions and 11 calculated properties. New reports distinguish toxicology and pharmacokinetic review signals, substrate and descriptor context, missing data and invalid predictions. To reinterpret the saved pilot without running a model, use `python tools/review_admet.py` with pandas and RDKit installed.

## WP3 reproducibility checks

Run `python tools/verify_evidence.py --json` to check the original nine manifests and the complete 55-file archive. The [WP3 guide](docs/reproducibility.md) covers the pinned offline and CPU environments, notebook and source checks, regression tests, CI reports and verification of new checkpoints. New runs include `reproducibility.json` in the final checkpoint.

## Workflow

```mermaid
flowchart TB
    subgraph S1["01 · MOLECULAR GENERATION"]
        A["<b>Initialise & prepare model</b><br/>Run ID · seed · numerical checks"] --> B["<b>Generate one candidate</b><br/>LlaMole · SMILES checks"]
    end

    subgraph S2["02 · CHEMICAL & DIAGNOSTIC SCREENING"]
        C["<b>Chemical triage & 3D preparation</b><br/>RDKit · ETKDG · MMFF/UFF · Open Babel"] --> D["<b>Structural prefilter</b><br/>Substructure alerts"]
        D --> E["<b>ADMET prediction</b><br/>ADMET-AI"]

        C --> F["<b>Early diagnostic feedback</b><br/>Status · alerts · next actions"]
        D --> F
        E --> F

        E --> G{"Early-stage verification<br/>passed?"}
        F -->|Evidence| G
    end

    subgraph S3["03 · REFERENCE-CONTROLLED DOCKING"]
        H["<b>Prepare reference system</b><br/>1HSG · Indinavir"] --> I["<b>Positive-control redocking</b><br/>AutoDock Vina"]

        I --> J{"Reference score in range?<br/>−13 to −8 kcal/mol"}

        J -->|Pass| K["<b>Reference RMSD</b><br/>Diagnostic · seal control evidence"]

        K --> L["<b>Candidate docking</b><br/>Verify control · same grid"]
    end

    subgraph S4["04 · STRUCTURAL ASSESSMENT & EVIDENCE"]
        M["<b>Structural assessment</b><br/>Contacts · Geometry · ASP25"] --> N["<b>Exploratory variant comparison</b><br/>PDBFixer · OpenMM · WT vs mutant"]

        N --> O["<b>Final verification & report</b><br/>Manifests · SHA-256 · Checkpoint"]
    end

    B --> C
    G -->|Pass| H
    L --> M

    C -->|Failure| X["Stop & investigate"]
    G -->|Fail| X
    J -->|Fail| X

    O -.-> P["<b>Future closed-loop optimisation</b><br/>Multiple candidates · Regeneration"]
    P -.-> B

    classDef step fill:#F8FAFC,stroke:#7894AD,color:#17354A,stroke-width:1.4px;
    classDef gate fill:#EDE9FE,stroke:#7862B1,color:#352760,stroke-width:2px;
    classDef feedback fill:#DFF3ED,stroke:#278176,color:#174F46,stroke-width:2px;
    classDef stop fill:#FCE8E6,stroke:#B65C55,color:#762D28;
    classDef future fill:#FFF4DD,stroke:#A47B3E,color:#654715,stroke-dasharray:5 4;
    classDef report fill:#17354A,stroke:#17354A,color:#FFFFFF;

    class A,B,C,D,E,H,I,K,L,M,N step;
    class G,J gate;
    class F feedback;
    class X stop;
    class P future;
    class O report;

    style S1 fill:#EDF4FA,stroke:#B4C7D9,color:#17354A
    style S2 fill:#F1F8F6,stroke:#A8CEC3,color:#174F46
    style S3 fill:#F3F0FA,stroke:#C4B9E3,color:#352760
    style S4 fill:#EDF4FA,stroke:#B4C7D9,color:#17354A
```

**Workflow legend:** Solid arrows represent the implemented workflow. Purple diamonds indicate control gates, green represents implemented diagnostic feedback, red indicates failure handling, and dashed gold paths represent planned closed-loop optimisation.

Structural and ADMET alerts are diagnostic rather than automatic rejection criteria. Reference RMSD is a diagnostic measure, not a hard acceptance gate. Automated feedback-guided molecular regeneration remains a planned extension.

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

**Recommended notebook for reviewers:** The [styled notebook](notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb) is the primary notebook for review and execution. Its 33 code cells include WP1, WP2 and WP3. The [original Fixed7 corrected notebook](notebooks/hiv_pipeline_fixed7_corrected.ipynb) retains the 30 historical code cells used for the pilot.

Both notebooks are output-free. The archived computational outputs from the successful pilot run are available in the evidence directory.

- **Run:** Import the styled notebook into Kaggle, select a T4 ×2 GPU accelerator, enable Internet access, and run all cells in a fresh session.
- **Inspect:** Review the [recorded evidence](evidence/) and [extracted source modules](src/moltrust/). The notebook is the execution entry point; the modules are provided for review, not as an independently validated package.
- **Verify:** From the repository root, verify the archived evidence offline with Python 3.9 or later:

```bash
python tools/verify_evidence.py
```

The verifier checks internal file consistency, not scientific accuracy or independently authenticated provenance. [Observed dependencies](requirements.txt) are not a complete environment lockfile.

## Scope and limitations

**Chemical validity versus chemical plausibility.** The generated candidate passed RDKit sanitisation but contains a protonated nitro representation, `[N+](=O)O`, with net formal charge +1. The original prefilter pooled an N–O bond alert from BRENK with PAINS. WP1 distinguishes the catalogues and flags the protonated nitro representation for review. The dominant protonation state remains unassessed. ADMET predictions refer to the recorded input and docking to the prepared ligand.

This pilot does not establish binding affinity, inhibition, efficacy, safety or drug resistance. Geometric proximity is not proof of a hydrogen bond, and variant docking scores are uncalibrated. Receptor and ligand protonation have not been systematically harmonised or assessed. Generator provenance is not independently established; reproducibility across independent runs and generalisation to other targets remain to be evaluated.

## Research Direction

Future work will expand molecular generation and screening to larger candidate libraries, introduce automated closed-loop optimisation guided by diagnostic feedback, and strengthen chemical and structural validation.

This small-molecule research direction is informed by drug-discovery research associated with a patent application currently being finalised at Hull York Medical School.

We also aim to adapt the underlying reliability framework to protein–protein and antibody–antigen complexes, building on our recent [Journal of Biological Chemistry study of MYPT1–PKA interactions](https://doi.org/10.1016/j.jbc.2026.113792).

These research activities provide scientific context; they do not constitute validation data for MolTrust. The proposed extensions are not implemented in the current prototype.

## Contributing

See the [contribution guide](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md).
For suspected vulnerabilities, follow the [security policy](SECURITY.md) before sharing details.

## Author and attribution

**Behnoosh Bahadori Jahromi, PhD**

MolTrust integrates established third-party methods: [LlaMole](https://github.com/liugangcode/Llamole), [RDKit](https://www.rdkit.org/), [ADMET-AI](https://github.com/swansonk14/admet_ai), [Open Babel](https://openbabel.org/), [AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina), [PDBFixer](https://github.com/openmm/pdbfixer) and [OpenMM](https://openmm.org/). The underlying algorithms remain attributable to their respective authors. Structural reference: [PDB 1HSG](https://www.rcsb.org/structure/1HSG).

## Acknowledgements
I gratefully acknowledge Dr Koorosh Aslansefat, Assistant Professor of Computer Science at the University of Hull, for his valuable technical guidance and constructive discussions during the development of MolTrust-Bio.

*Independent research software project. Research prototype under active development.*
