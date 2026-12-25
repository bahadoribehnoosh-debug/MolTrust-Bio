"""WP3 integrity tests. All changes to archive fixtures occur in temporary copies."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import pandas as pd

from test_wp1 import CELLS, F, P, ROOT, SRC
import admet_interpretation as A
import chemical_quality as Q
import reproducibility as R

sys.path.insert(0, str(ROOT / "tools"))
from check_reproducibility import notebooks, STYLED
from verify_evidence import fixed7, RUN, RUN_ID


class RepositoryTests(unittest.TestCase):
    def test_inventory(self):
        r = fixed7()
        self.assertEqual((r["inventory_files"], r["references"], r["distinct_references"]),
                         (55, 66, 43))
        self.assertEqual(len(r["manifests"]), 9)

    def test_module_parity(self):
        self.assertEqual(len(notebooks()["modules"]), 13)

    def test_notebook_drift(self):
        for needle in ("def verify_run(run):", "def bind_docking(candidate_tag, parent):"):
            with self.subTest(needle=needle), tempfile.TemporaryDirectory() as tmp:
                book = Path(tmp) / "edited.ipynb"
                book.write_text(STYLED.read_text().replace(needle, needle + "  # changed"))
                with self.assertRaisesRegex(ValueError, "Notebook drift"):
                    notebooks(book)

    def test_json_error_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            check = subprocess.run([sys.executable, str(ROOT / "tools/verify_evidence.py"),
                                    "--run", tmp, "--json"], capture_output=True, text=True)
            self.assertEqual(check.returncode, 1)
            self.assertEqual(json.loads(check.stdout)["status"], "failed")


class InventoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.run = self.base / "runs" / RUN_ID
        shutil.copytree(RUN, self.run)
        self.folder = self.run / "round_01"

    def test_supplemental_files(self):
        for rel in ("packages_final.txt", "source.json", "round_01/triage/lig000.sdf",
                    "round_01/hivpr_cand000.sdf", "round_01/generation_manifest.json"):
            path = self.run / rel
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "Fixed7 file mismatch"):
                fixed7(self.run)
            path.write_bytes(original)

    def test_added_missing_and_failed(self):
        extra = self.run / "extra"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "file mismatch"):
            fixed7(self.run)
        extra.rename(self.folder / "FAILED.json")
        with self.assertRaisesRegex(ValueError, "Failure record"):
            fixed7(self.run)
        (self.folder / "FAILED.json").unlink()
        (self.folder / "results/admet_ai.csv").unlink()
        with self.assertRaisesRegex(ValueError, "file mismatch"):
            fixed7(self.run)

    def test_symlink_and_duplicate_json_key(self):
        link = self.folder / "link"
        link.symlink_to(self.run / "source.json")
        with self.assertRaisesRegex(ValueError, "Unsafe entry"):
            R.inventory(self.run)
        link.unlink()
        link.write_text('{"files": {}, "files": {}}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            R.read(link)

    def test_manifest_identity_paths_and_hashes(self):
        path = self.folder / "generation_manifest.json"
        for field, value, reason in [
            ("run_id", "other", "identity"), ("round_dir", "other", "identity"),
            ("seed", -1, "seed"), ("files", {"../source.json": "x"}, "unsafe"),
            ("files", {"/missing": "x"}, "unsafe"),
            ("files", {"generation.log": "x"}, "hash mismatch"),
        ]:
            with self.subTest(field=field):
                record = R.read(RUN / "round_01" / path.name)
                record[field] = value
                P.write_json(path, record)
                with self.assertRaisesRegex(ValueError, reason):
                    R.audit(self.run, RUN_ID, R.inventory(self.run), historical=True)

    def prepare_reports(self):
        # Retrofit temporary audit inputs only, using the existing CSV as a fixture.
        results = self.folder / "results"
        meta = R.read(self.folder / "triage_manifest.json")
        identity = dict(run_id=RUN_ID, round_dir="round_01")
        parent = meta["parent_smiles"]
        quality = Q.assess(P.one_generated()["smiles"], parent, self.folder / "triage/lig000.sdf")
        quality.update(**identity, decision="retained", prefilter="flagged")
        P.write_json(results / "chemical_quality.json", quality)
        pre = R.read(results / "feedback_prefilter.json")
        P.write_json(results / "feedback_prefilter.json", dict(pre, decision="retained"))
        df = pd.read_csv(results / "admet_ai.csv")
        report = A.interpret(df, parent, model_version="2.0.1", **identity)
        P.write_json(results / "admet_interpretation.json", report)
        extended, detail = A.tables(df, report)
        extended.to_csv(results / "admet_extended.csv", index=False)
        detail.to_csv(results / "admet_endpoints.csv", index=False)
        event = R.read(results / "feedback_admet.json")
        event.update({k: report[k] for k in ("summary", "status", "policy", "model_version")})
        P.write_json(results / "feedback_admet.json", event)
        for name, additions in [
            ("triage_manifest.json", ["triage/lig000.sdf", "triage/lig000.pdbqt"]),
            ("rdkit_complete.json", []),
            ("prefilter_complete.json", ["results/chemical_quality.json", "triage/lig000.sdf",
                                         "triage/lig000.pdbqt"]),
            ("early_feedback_manifest.json", ["prefilter_complete.json", "results/chemical_quality.json",
                                              "results/admet_endpoints.csv", "results/admet_interpretation.json"]),
        ]:
            path = self.folder / name
            manifest = R.read(path)
            manifest["files"] = {p: R.digest(self.folder / p) for p in [*manifest["files"], *additions]}
            P.write_json(path, manifest)

    def test_report_and_checkpoint_round_trip(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, HIV_RUN_DIR=str(self.run),
                                          HIV_ROUND_DIR=str(self.folder)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.prepare_reports()
            for name in R.MODULES:
                shutil.copy2(SRC / (name + ".py"), self.base)
            stack.enter_context(patch.dict(sys.modules, {"IPython.display": type(
                "Display", (), {"display": staticmethod(lambda obj: None)})}))
            if os.environ.get("WP2_LIVE") != "1":
                # Minimal stand-ins for assets absent from the offline profile.
                stack.enter_context(patch.dict(sys.modules, {"torch": type("Torch", (), {
                    "__version__": "fixture", "version": type("Build", (), {"cuda": None}),
                    "cuda": type("GPU", (), {"device_count": staticmethod(lambda: 0)})})}))
                for task in ("classification", "regression"):
                    folder = self.base / f"admet_ai/resources/models/admet_{task}"
                    folder.mkdir(parents=True)
                    for n in range(5):
                        (folder / f"model_{n}.pt").write_bytes(b"fixture")
                fake = type("Package", (), {"version": "2.0.1", "locate_file": self.base.joinpath})
                stack.enter_context(patch.object(R.metadata, "distribution", return_value=fake))
            namespace = dict(P=P, F=F, BASE=self.base, importlib=importlib, subprocess=subprocess, sys=sys)
            exec(CELLS[-1], namespace)
            path = self.run / R.REPORT
            data = R.read(path)
            self.assertEqual(data["audit"], R.verify_run(self.run))
            self.assertEqual(len(data["runtime"]["modules"]), 13)
            if os.environ.get("WP2_LIVE") == "1":
                self.assertEqual(len(data["runtime"]["asset_sha256"]["admet_ai"]), 10)
            before = path.read_bytes()
            exec(CELLS[-1], namespace)
            self.assertEqual(before, path.read_bytes())
            with zipfile.ZipFile(next(self.base.glob("*.zip"))) as archive:
                archive.extractall(self.base / "replay")
            replay = self.base / "replay" / RUN_ID
            command = [sys.executable, str(ROOT / "tools/verify_evidence.py"),
                       "--run", str(replay), "--json"]
            self.assertEqual(json.loads(subprocess.check_output(command))["status"], "passed")
            (replay / "packages_final.txt").write_text("changed")
            with self.assertRaisesRegex(ValueError, "inventory"):
                R.record(replay, self.base)
            data["runtime"]["torch"] = "changed"
            P.write_json(path, data)
            with self.assertRaisesRegex(ValueError, "Runtime metadata"):
                R.verify_run(self.run)
            data = json.loads(before)
            data["audit"]["seed"] = -1
            P.write_json(path, data)
            with self.assertRaisesRegex(ValueError, "summary"):
                R.verify_run(self.run)
