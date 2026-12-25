"""Offline regression and notebook integration tests for WP1."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/moltrust"
ARCHIVE = ROOT / "evidence/run_afecfbc0820f40e3a0f8ed53ad591ce3/round_01"
BOOK = ROOT / "notebooks/MolTrust_Pipeline_Fixed7_Styled.ipynb"
CELLS = ["".join(c["source"]) for c in json.loads(BOOK.read_text())["cells"]
         if c["cell_type"] == "code"]
sys.path.insert(0, str(SRC))
import chemical_quality as q
import provenance as P
import early_feedback as F
with patch.dict(os.environ, HIV_ROUND_DIR="unused"):
    import gates_extra as gates


class QualityTests(unittest.TestCase):
    def test_pilot_catalogue_and_charge(self):
        df = pd.read_csv(ARCHIVE / "results/triage.csv")
        row = gates.prefilter(df, verbose=False, sdf=ARCHIVE / "triage/lig000.sdf").iloc[0]
        self.assertFalse(row.pains)
        self.assertEqual(row.pains_reason, "")
        self.assertTrue(row.brenk)
        self.assertIn("Oxygen-nitrogen_single_bond", row.brenk_reason)
        self.assertEqual((row.prefilter, row.decision), ("flagged", "retained"))
        record = json.loads(row.quality_json)
        self.assertEqual(record["parent"]["formal_charge"], 1)
        self.assertIn("protonated_nitro", record["warnings"])
        self.assertEqual(record["triage_sdf"]["status"], "match")
        self.assertFalse(gates.pains([row.smiles], False).iloc[0].flagged)

    def test_multiple_catalogues(self):
        hits = q.assess("Oc1ccccc1O")["alerts"]
        for name in ("PAINS_B", "BRENK", "NIH"):
            self.assertTrue(hits[name])

    def test_neutral_nitro_and_complete_matches(self):
        r = q.assess("C[N+](=O)[O-]")
        self.assertFalse(r["parent"]["protonated_nitro"])
        self.assertEqual(r["parent"]["formal_charge"], 0)
        self.assertEqual(len(r["parent"]["charged_atoms"]), 2)
        self.assertGreaterEqual(len(r["alerts"]["BRENK"]), 2)

    def test_salt_and_charge_change(self):
        r = q.assess("CC(=O)[O-].[Na+]", "CC(=O)O")
        self.assertEqual(r["input"]["fragment_count"], 2)
        self.assertIn("parent_changed", r["warnings"])
        self.assertIn("charge_changed", q.assess("CC(=O)[O-]")["warnings"])

    def test_stereo(self):
        for smiles in ("CC(O)Cl", "CC=CC"):
            self.assertIn("unassigned_stereo", q.assess(smiles)["warnings"])
        for smiles in ("C[C@H](O)Cl", "C/C=C/C"):
            self.assertNotIn("unassigned_stereo", q.assess(smiles)["warnings"])

    def test_tautomers(self):
        r = q.assess("CC(C)=O")
        self.assertIn("multiple_tautomers", r["warnings"])
        self.assertEqual(r["protonation_at_ph"], "not_assessed")
        self.assertEqual(r["tautomers"]["status"], "Completed")
        with patch.object(q, "TAUTOMER_LIMIT", 1):
            self.assertIn("tautomer_search_incomplete", q.assess("CC(C)=O")["warnings"])

    def test_bad_input_and_parent_mismatch(self):
        for bad in (None, "", "*CC", "C1", "C(C)(C)(C)(C)C", "CCC trailing"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                q.assess(bad)
        with self.assertRaisesRegex(ValueError, "identity"):
            q.assess("CCO", "CCN")
        self.assertEqual(q.assess("OCC", "CCO")["status"], "diagnostic_clear")

    def test_sdf_identity_and_stereo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.sdf"
            block = Chem.MolToMolBlock(q.parse("C[C@H](O)Cl")) + "$$$$\n"
            path.write_text(block)
            r = q.assess("CC(O)Cl", sdf=path)
            self.assertIn("stereo_added_in_preparation", r["warnings"])
            for other in ("C[C@@H](O)Cl", "CCO"):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    q.assess(other, sdf=path)
            path.write_text(block * 2)
            with self.assertRaisesRegex(ValueError, "one readable"):
                q.assess("CC(O)Cl", sdf=path)

    def test_missing_catalogue(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            q._catalog("UNAVAILABLE")

    def test_duplicate_rows_and_opt_in_exclusion(self):
        df = pd.DataFrame({"smiles": ["c1ccccc1", "Oc1ccccc1O", "c1ccccc1", "CC(C)=O"],
                           "mw": [78, 110, 510, 58]}, index=[4, 2, 4, 0])
        out = gates.prefilter(df, verbose=False)
        self.assertEqual(len(out), 4)
        self.assertTrue((out.decision == "retained").all())
        self.assertEqual(out.prefilter.tolist().count("flagged"), 3)
        self.assertEqual(out.loc[2, "dock_priority"], 1)
        kept = gates.prefilter(df, drop=True, verbose=False)
        self.assertCountEqual(kept.smiles, ["c1ccccc1", "CC(C)=O"])

    def test_invalid_descriptor(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            gates.prefilter(pd.DataFrame([{"smiles": "CCO", "mw": float("nan")}]))


class NotebookFixture(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "runs/sample/round_01"
        (root / "results").mkdir(parents=True)
        stack.enter_context(patch.dict(os.environ, HIV_ROUND_DIR=str(root), HIV_RUN_DIR=str(root.parent)))
        stack.enter_context(patch.object(sys, "path", sys.path.copy()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.ns = dict(P=P, F=F, json=json)
        self.root = root

    def execute(self, marker):
        code, = [c for c in CELLS if marker in c and not c.startswith("%%writefile")]
        exec(code, self.ns)

    def start(self, smiles):
        P.write_json(self.root / "llamole_outputs.json",
                     {"n_requested": 1, "generated": [{"smiles": smiles}]})
        P.seal("generation_manifest.json", [self.root / "llamole_outputs.json"])
        self.execute('with F.stage("rdkit")')


class NotebookTests(NotebookFixture):
    def test_embedded_modules_and_syntax(self):
        for name in ("chemical_quality.py", "gates_extra.py", "early_feedback.py", "triage.py"):
            code, = [c for c in CELLS if c.startswith("%%writefile /kaggle/working/" + name + "\n")]
            self.assertEqual(code.split("\n", 1)[1], (SRC / name).read_text())
        for code in CELLS:
            compile(code.split("\n", 1)[1] if code.startswith("%%writefile") else code,
                    str(BOOK), "exec")

    def test_rejection(self):
        with self.assertRaisesRegex(RuntimeError, "too_small"):
            self.start("CC")
        self.assertEqual(F.read_event("rdkit")["status"], "rejected")

    def test_preparation_failure(self):
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "obabel"):
            self.start("COc1ccccc1")
        self.assertEqual(F.read_event("rdkit")["status"], "preparation_failed")

    @unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
    def test_clear_screen(self):
        self.start("COc1ccccc1")
        self.execute('with F.stage("prefilter")')
        report = F.verify_quality()
        self.assertEqual(report["status"], "diagnostic_clear")
        self.assertEqual(report["decision"], "retained")
        self.assertEqual(F.read_event("prefilter")["status"], "diagnostic_clear")

    @unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
    def test_wrong_report_round_even_if_resealed(self):
        self.start("COc1ccccc1")
        self.execute('with F.stage("prefilter")')
        path = self.root / "results/chemical_quality.json"
        report = F.verify_quality()
        report["round_dir"] = "round_02"
        P.write_json(path, report)
        manifest = self.root / "prefilter_complete.json"
        record = json.loads(manifest.read_text())
        record["files"]["results/chemical_quality.json"] = P.digest(path)
        P.write_json(manifest, record)
        with self.assertRaisesRegex(RuntimeError, "identity or decision mismatch"):
            F.verify_quality()

    @unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
    def test_missing_triage_file_stops_prefilter(self):
        self.start("COc1ccccc1")
        (self.root / "triage/lig000.sdf").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            self.execute('with F.stage("prefilter")')
        self.assertFalse((self.root / "prefilter_complete.json").exists())

    @unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
    def test_calculation_failure(self):
        self.start("COc1ccccc1")
        with patch.object(q, "alerts", side_effect=RuntimeError("catalogue failure")):
            with self.assertRaisesRegex(RuntimeError, "catalogue failure"):
                self.execute('with F.stage("prefilter")')
        self.assertEqual(F.read_event("prefilter")["status"], "calculation_failed")
        self.assertTrue((self.root / "FAILED.json").exists())

    @unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
    def test_notebook_reuse_and_integrity(self):
        self.start("Oc1ccccc1O")
        self.execute('with F.stage("prefilter")')
        report = F.verify_quality()
        self.assertEqual(report["decision"], "retained")
        self.assertEqual(report["prefilter"], "flagged")
        self.execute('with F.stage("prefilter")')
        self.assertEqual(report, F.verify_quality())
        # Exercise only the ADMET interface using synthetic values, offline.
        class Model:
            def predict(self, smiles):
                return pd.DataFrame({"smiles": smiles, "hERG": [0.1]})
        with patch.dict(sys.modules, admet_ai=type("Stub", (), {"ADMETModel": Model, "__version__": "2.0.1"})), \
                patch("subprocess.check_output", return_value="test"):
            self.execute('with F.stage("admet")')
        F.verify_completed()
        for rel in ("results/chemical_quality.json", "triage/lig000.sdf", "triage/lig000.pdbqt"):
            path = self.root / rel
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(RuntimeError, "Artifact changed"):
                F.verify_completed()
            path.write_bytes(original)
        F.verify_completed()


if __name__ == "__main__":
    unittest.main()
