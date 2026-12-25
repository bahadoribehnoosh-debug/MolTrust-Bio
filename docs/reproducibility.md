# WP3 reproducibility checks

There are three separate questions to answer. Are the archived files intact? Does the current software pass its tests? Can a reviewer verify a completed WP3 checkpoint? Each check below works without rerunning molecular generation or docking.

## 1. Check the historical pilot

From the repository root with Python 3.9 or later, run either output format.

```sh
python tools/verify_evidence.py
python tools/verify_evidence.py --json
```

The standard-library verifier checks the nine original manifests, 66 references to 43 distinct files, the two extracted pilot scripts and the historical notebook. A separate [Fixed7 inventory](../tools/fixed7-inventory.json) pins all 55 files from commit `b1d1701e154bd111b17e40465f6bb26a4f59c599`. This adds coverage for package snapshots, source metadata, prepared structures and manifests outside the original file maps. The tool also checks run, round, molecule and seed consistency. A failure returns a nonzero exit code.

Keep new reports outside the historical run directory. Added, deleted and modified files, symbolic links, duplicate manifest keys and failure markers are rejected. Keep the historical inventory fixed when developing future versions. A new experiment needs its own run directory.

## 2. Check the working tree

Both environments target CPython 3.11 on Linux x86-64. Start from the repository root. Environment setup requires package access or a prepared wheel cache. The test command itself needs no network. Run the following in a clean checkout and keep the virtual environments and redirected reports outside it.

### Offline regression tests

```sh
python3.11 -m venv ../moltrust-offline
../moltrust-offline/bin/python -m pip install --only-binary=:all: --require-hashes -r environments/offline.txt
PATH="$PWD/../moltrust-offline/bin:$PATH" ../moltrust-offline/bin/python -B tools/check_reproducibility.py > ../verification.json
```

The [offline lock](../environments/offline.txt) pins 19 distributions with SHA-256 wheel hashes, including RDKit, NumPy, pandas, Open Babel and notebook validation. To install from a local wheel cache, add `--no-index --find-links=/path/to/wheels` to the pip command. Only the ADMET-AI inference test is skipped. Any other skip fails the check. The offline checkpoint test uses placeholder model files and hardware metadata.

### Full CPU regression tests

```sh
python3.11 -m venv ../moltrust-model
../moltrust-model/bin/python -m pip install -r environments/model-cpu.txt
PATH="$PWD/../moltrust-model/bin:$PATH" ../moltrust-model/bin/python -B tools/check_reproducibility.py --model > ../verification-model.json
```

The [CPU package list](../environments/model-cpu.txt) pins the tested package versions and a CPU PyTorch wheel. Only the PyTorch URL includes a wheel hash in this profile. The model check requires ADMET-AI 2.0.1 and runs actual inference on public test structures. It also checks the installed endpoint metadata and records ten model file hashes during the temporary checkpoint test. No test may skip in this profile.

The [runner](../tools/check_reproducibility.py) sends progress to stderr and writes a JSON report to stdout. Inspect the process exit code and the top-level `status`. Reports include the commit and dirty state when Git is available, profile and dependency versions, lock digest, historical audit, notebook inventory, failures and skipped test names. A dirty checkout can pass. Use a clean commit for results intended for others.

Both profiles validate both notebooks, compile their Python cells without running the full workflow and compare all 13 embedded modules with `src/moltrust/`. This includes the two modules written from Python string literals. The final reporting cell is exercised using a temporary copy of historical data with reconstructed WP1 and WP2 reports. The test checks a newly extracted checkpoint and confirms detection of modified files. It does not represent a new experiment.

### Continuous integration

The [GitHub Actions workflow](../.github/workflows/reproducibility.yml) runs the offline profile on pushes and pull requests in `bahadoribehnoosh-debug/MolTrust-Bio` and `houman96/MolTrust-Bio` when Actions is enabled. It uses read-only repository permissions, commit-pinned actions and the hashed wheel list. Look for the `verification` artifact on the run page. It contains the JSON report and is retained for 14 days. The local commands above also work independently of Actions.

## 3. Verify a new checkpoint

Use a fresh notebook session for WP3. When the [styled notebook](../notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb) reaches the final report, it creates `reproducibility.json` in the run directory before the checkpoint ZIP. Extract a trusted checkpoint to an empty location, preserve the run ID as the directory name and run

```sh
python tools/verify_evidence.py --run /path/to/extracted/RUN_ID --json
```

The verifier reads files without importing or executing code in the checkpoint. It checks all files against the final inventory, the stage manifests and their links, feedback identity, report metadata and the recorded summary. It supports the current single-round WP3 format. A partial checkpoint without the final report will fail this check. Repeating the final cell verifies an existing report and leaves the original package snapshot intact.

### Provenance and limitations

- The final record covers the seed, LlaMole source revision, Python, OS, CPU architecture, Torch, CUDA build, visible GPU names, available Open Babel and Vina binaries, module files, ADMET model files and available adapter assets. Assets are inspected at report time. Missing tool details use null and an absent adapter directory produces an empty map.
- Inventory hashes cover regular files under the run except the report itself. A separate checksum covers runtime metadata. Store a trusted copy of the report outside the checkpoint if independent comparison is needed. A party able to replace both files and hashes could create a consistent archive.
- Identical files do not establish which model path executed, the exact base model weights, scientific validity, or deterministic GPU results. The historical [requirements](../requirements.txt) remain observations from Kaggle. Neither test profile recreates the complete Kaggle environment.
- Review package snapshots and logs for private paths or credentials before sharing checkpoints. The CI job uploads the verification summary only.
