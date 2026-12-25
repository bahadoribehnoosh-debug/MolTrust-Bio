"""Run repository checks and print a JSON report. Progress goes to stderr."""
import argparse
import ast
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import unittest

from verify_evidence import ROOT, fixed7
from reproducibility import MODULES, digest, require

STYLED = ROOT / "notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb"


def notebooks(styled=STYLED):
    """Validate notebook structure and compare every embedded module without executing cells."""
    import nbformat

    modules = {}
    counts = {}
    for path in (ROOT / "notebooks/hiv_pipeline_fixed7_corrected.ipynb", styled):
        book = json.loads(path.read_text(encoding="utf-8"))
        nbformat.validate(book)
        cells = [c for c in book["cells"] if c["cell_type"] == "code"]
        counts[path.name] = len(cells)
        for cell in cells:
            require(not cell["outputs"], f"Unexpected saved output in {path.name}")
            code = "".join(cell["source"])
            found = []
            if code.startswith("%%writefile "):
                command, code = code.split("\n", 1)
                found.append((Path(command.split()[-1]).name, code))
            tree = ast.parse(code)
            compile(tree, str(path), "exec")
            if path != styled:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "write_text"):
                    continue
                target = node.func.value
                if isinstance(target, ast.BinOp) and isinstance(target.right, ast.Constant):
                    filename = target.right.value
                    if isinstance(filename, str) and filename.endswith(".py"):
                        found.append((filename, ast.literal_eval(node.args[0])))
            for name, body in found:
                require(name not in modules, f"Repeated notebook module: {name}")
                modules[name] = body
    src = ROOT / "src/moltrust"
    expected = {p.name for p in src.glob("*.py")}
    require(expected == {f"{m}.py" for m in MODULES} == set(modules), "Module inventory mismatch")
    for name in sorted(expected):
        require((src / name).read_bytes() == modules[name].encode(), f"Notebook drift: {name}")
    return {"code_cells": counts, "styled_sha256": digest(styled), "modules": sorted(expected)}


def environment(profile):
    lock = ROOT / "environments" / (profile + ".txt")
    versions = {}
    for line in lock.read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        if line.startswith("torch @ "):
            name, expected = "torch", "2.8.0+cpu"
        else:
            name, expected = line.split()[0].split("==")
        actual = metadata.version(name)
        require(actual == expected, f"{name} {actual} differs from {expected}")
        versions[name] = actual
    require(platform.python_version_tuple()[:2] == ("3", "11"), "Expected Python 3.11")
    require(shutil.which("obabel"), "Open Babel is required for the full check")
    obabel = subprocess.check_output(["obabel", "-V"], text=True).strip()
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True, stdout=sys.stderr)
    return {"profile": profile, "lock_sha256": digest(lock), "versions": versions,
            "python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "obabel": obabel}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Require CPU inference with ADMET-AI")
    args = parser.parse_args()
    profile = "model-cpu" if args.model else "offline"
    os.environ["WP2_LIVE"] = "1" if args.model else "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    summary = {"schema": 1, "profile": profile, "status": "failed"}
    try:
        if (ROOT / ".git").exists():
            def git(*args):
                return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
            summary.update(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
        summary["fixed7"] = fixed7()
        summary["notebooks"] = notebooks()
        summary["environment"] = environment(profile)
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        skipped = [test.id() for test, reason in result.skipped]
        summary["tests"] = {"total": result.testsRun, "skipped": skipped,
                            "failures": [t.id() for t, _ in result.failures + result.errors]}
        expected = [] if args.model else ["test_wp2.ReportTests.test_real_model_and_metadata"]
        require(result.testsRun and result.wasSuccessful() and skipped == expected,
                "Regression failure or unexpected skip")
        summary["status"] = "passed"
    except Exception as exc:
        summary["error"] = str(exc)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return int(summary["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
