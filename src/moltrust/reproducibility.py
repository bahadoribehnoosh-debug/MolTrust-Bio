"""WP3 offline inventory and provenance for a completed single-round run."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess

REPORT = "reproducibility.json"
MANIFESTS = {
    "contacts_manifest.json", "control_manifest.json", "docking_manifest.json",
    "early_feedback_manifest.json", "generation_manifest.json", "prefilter_complete.json",
    "rdkit_complete.json", "resistance_manifest.json", "triage_manifest.json",
}
MODULES = (
    "admet_gate", "admet_interpretation", "chemical_quality", "docking",
    "early_feedback", "gates_extra", "interactions", "mutate", "provenance",
    "release_checks", "reproducibility", "run_llamole", "triage",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate JSON key in {path.name}")
        return obj
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def inventory(run):
    """Use only the files found locally, never paths provided by a manifest."""
    require(run.is_dir() and not run.is_symlink(), "Invalid run directory")
    files = {}
    for path in sorted(run.rglob("*")):
        rel = path.relative_to(run).as_posix()
        require(not path.is_symlink() and "\\" not in rel, f"Unsafe entry: {rel}")
        require(path.name != "FAILED.json", "Failure record found")
        if path.is_dir():
            continue
        require(path.is_file(), f"Not a regular file: {rel}")
        if rel != REPORT:
            files[rel] = digest(path)
    return files


def audit(run, run_id, files, *, historical=False):
    """Verify identities, links and contents without importing any archived code."""
    folder = run / "round_01"
    observed = {p.name for p in folder.glob("*.json")
                if p.name.endswith(("_manifest.json", "_complete.json"))}
    require(observed == MANIFESTS, "Manifest inventory mismatch")
    require({p.name for p in run.glob("round_*")} == {"round_01"}, "Unexpected round")
    required = {"source.json", "packages_generation.txt", "packages_admet.txt", "packages_final.txt"}
    required.update("round_01/" + name for name in (
        "llamole_outputs.json", "generation_provenance.json", "generation_script.py",
        "release_checks.py", "triage/lig000.sdf", "triage/lig000.pdbqt", "hivpr_cand000.sdf"))
    require(required <= files.keys(), f"Missing run files: {sorted(required - files.keys())}")
    source = read(run / "source.json")
    require(re.fullmatch("[0-9a-f]{40}", source["llamole_commit"]), "Missing LlaMole revision")
    outputs = read(folder / "llamole_outputs.json")
    require(outputs["n_requested"] == len(outputs["generated"]) == 1, "Candidate count mismatch")
    generated = outputs["generated"][0]
    require(generated["seed"] == outputs["seed"], "Generation seed mismatch")
    provenance = read(folder / "generation_provenance.json")
    require(provenance["generation_sha256"] == files["round_01/llamole_outputs.json"],
            "Generation output identity mismatch")
    parent = read(folder / "triage_manifest.json")["parent_smiles"]
    require(parent and generated["smiles"], "Missing molecule identity")
    identity = {"run_id": run_id, "round_dir": "round_01"}
    molecule = {"generated_smiles": generated["smiles"], "parent_smiles": parent}
    refs, counts = set(), {}
    for name in sorted(MANIFESTS):
        manifest = read(folder / name)
        require(all(manifest[k] == v for k, v in identity.items()), f"{name}: identity mismatch")
        require(all(manifest.get(k, v) == v for k, v in molecule.items()), f"{name}: molecule mismatch")
        if name == "generation_manifest.json":
            require(manifest["seed"] == outputs["seed"], "Manifest seed mismatch")
        mapping = manifest["files"]
        require(isinstance(mapping, dict) and mapping, f"{name}: empty file map")
        for rel, expected in mapping.items():
            key = "round_01/" + rel
            require(key in files, f"{name}: missing or unsafe reference {rel}")
            require(files[key] == expected, f"{name}: hash mismatch for {rel}")
            require((folder / rel).stat().st_size, f"Empty file: {rel}")
            refs.add(rel)
        counts[name] = len(mapping)
    events = {}
    for stage in ("rdkit", "prefilter", "admet"):
        event = read(folder / "results" / f"feedback_{stage}.json")
        events[stage] = event
        expected = {**identity, **molecule, "stage": stage}
        require(all(event[k] == v for k, v in expected.items()), f"{stage}: feedback mismatch")
        allowed = {"rdkit": {"passed"}, "prefilter": {"flagged", "diagnostic_clear"},
                   "admet": {"diagnostic_clear", "flagged", "flagged_incomplete", "incomplete"}}
        require(event["status"] in allowed[stage], f"{stage}: incomplete stage")
    if not historical:
        early = read(folder / "early_feedback_manifest.json")["files"]
        for name in ("chemical_quality.json", "admet_interpretation.json", "admet_endpoints.csv",
                     "admet_ai.csv", "admet_extended.csv", "feedback_admet.json"):
            require("results/" + name in early, f"Missing early evidence: {name}")
        reports = {}
        for name in ("chemical_quality.json", "admet_interpretation.json"):
            report = read(folder / "results" / name)
            reports[name] = report
            require(all(report[k] == v for k, v in {**identity, "parent_smiles": parent}.items()),
                    f"{name}: report identity mismatch")
        chemistry = reports["chemical_quality.json"]
        require(chemistry["decision"] == events["prefilter"]["decision"] == "retained"
                and chemistry["prefilter"] == events["prefilter"]["status"]
                and chemistry["generated_smiles"] == generated["smiles"], "WP1 feedback mismatch")
        admet = reports["admet_interpretation.json"]
        require(all(admet[key] == events["admet"][key]
                    for key in ("summary", "status", "model_version", "policy"))
                and admet["summary"]["valid_predictions"] > 0, "ADMET feedback mismatch")
    return {**identity, "llamole_commit": source["llamole_commit"], "seed": outputs["seed"],
            "generator_path": provenance["generator_path"], "manifests": counts,
            "references": sum(counts.values()), "distinct_references": len(refs),
            "inventory_files": len(files)}


def tool(path, flag):
    if not path or not Path(path).is_file():
        return None
    proc = subprocess.run([str(path), flag], capture_output=True, text=True, timeout=15, check=True)
    return {"version": (proc.stdout or proc.stderr).strip().splitlines()[0], "sha256": digest(path)}


def runtime(base):
    """Record local assets at report time. Do not copy model weights or environment variables."""
    import torch

    package = metadata.distribution("admet-ai")
    models = Path(package.locate_file("admet_ai/resources/models"))
    adapter = base / "Llamole/saves/Qwen2-7B-Instruct-Adapter"
    assets = {}
    for label, root, patterns in (("admet_ai", models, ("*.pt",)),
                                  ("adapter", adapter, ("adapter_model.*", "adapter_config.json"))):
        assets[label] = {p.relative_to(root).as_posix(): digest(p) for pattern in patterns
                         for p in sorted(root.rglob(pattern)) if p.is_file()}
    return {
        "python": platform.python_version(), "system": platform.system(),
        "machine": platform.machine(), "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "openbabel": tool(shutil.which("obabel"), "-V"), "vina": tool(base / "vina", "--version"),
        "admet_ai": package.version, "asset_sha256": assets,
        "base_model_weights": "not independently verified",
        "modules": {name + ".py": digest(base / (name + ".py")) for name in MODULES},
    }


def runtime_digest(info):
    canonical = json.dumps(info, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def record(run, base):
    """Write once after the final package snapshot, before the final checkpoint."""
    path = run / REPORT
    if path.exists():
        return verify_run(run)
    files = inventory(run)
    result = audit(run, run.name, files)
    data = {"schema": 1, "audit": result, "runtime": runtime(base), "files": files}
    data["runtime_sha256"] = runtime_digest(data["runtime"])
    verify_runtime(data)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")
    return result


def verify_runtime(data):
    runtime_info = data["runtime"]
    require(runtime_digest(runtime_info) == data["runtime_sha256"], "Runtime metadata mismatch")
    modules = runtime_info["modules"]
    require(set(modules) == {s + ".py" for s in MODULES}, "Module inventory mismatch")
    for filename, artifact in (("run_llamole.py", "generation_script.py"),
                               ("release_checks.py", "release_checks.py")):
        require(modules[filename] == data["files"]["round_01/" + artifact],
                f"Run source mismatch: {filename}")
    expected = {f"admet_{task}/model_{n}.pt" for task in ("classification", "regression")
                for n in range(5)}
    require(runtime_info["admet_ai"] == "2.0.1"
            and expected <= runtime_info["asset_sha256"]["admet_ai"].keys(),
            "ADMET model metadata missing")


def verify_run(run):
    files = inventory(run)
    data = read(run / REPORT)
    require(data["schema"] == 1, "Unknown WP3 report schema")
    require(files == data["files"], "Run inventory or hash mismatch")
    result = audit(run, run.name, files)
    require(result == data["audit"], "Run summary mismatch")
    verify_runtime(data)
    return result
