"""WP2 regression tests. WP2_LIVE=1 also tests the installed model on CPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from test_wp1 import ARCHIVE, CELLS, F, NotebookFixture, P, SRC
import admet_interpretation as A


def interpret(df, parent="COc1ccccc1", version="2.0.1"):
    return A.interpret(df, parent, model_version=version, run_id="test", round_dir="round_01")


def example(**values):
    return interpret(pd.DataFrame([dict(smiles="COc1ccccc1", **values)]))


class EndpointTests(unittest.TestCase):
    def test_archived_evidence_and_decisions(self):
        df = pd.read_csv(ARCHIVE / "results/admet_ai.csv")
        original = df.copy()
        report = interpret(df, df.smiles.iloc[0])
        summary = report["summary"]
        self.assertEqual(len(report["reference_percentiles"]), 52)
        self.assertEqual(report["unmapped_columns"], [])
        self.assertEqual(len(report["endpoints"]), 52)
        self.assertEqual((summary["valid_predictions"], summary["expected_predictions"]), (40, 41))
        self.assertEqual(summary["valid_descriptors"], 11)
        self.assertEqual(summary["review"], ["hERG", "AMES", "DILI"])
        self.assertEqual(summary["context"], ["CYP3A4_Substrate_CarbonMangels"])
        self.assertEqual(summary["invalid"], ["Half_Life_Obach"])
        self.assertEqual(report["status"], "flagged_incomplete")
        stored = json.loads((ARCHIVE / "results/feedback_admet.json").read_text())
        rows = {e["endpoint"]: e for e in report["endpoints"]}
        self.assertLess(rows["Half_Life_Obach"]["value"], 0)
        self.assertEqual(set(A.RULES), {e["endpoint"] for e in stored["endpoints"]})
        for item in stored["endpoints"]:
            new = rows[item["endpoint"]]
            self.assertEqual(new["threshold"], item["configured_threshold"])
            self.assertEqual(new["pilot_crossed"], item["status"] == "flagged")
            self.assertEqual(new["threshold_source"], A.PILOT)
        extended, detail = A.tables(df, report)
        self.assertEqual(len(detail), 52)
        pd.testing.assert_frame_equal(df, original)
        pd.testing.assert_frame_equal(extended[original.columns], original)
        json.dumps(report, allow_nan=False)

    def test_offline_review_command(self):
        command = SRC.parents[1] / "tools/review_admet.py"
        report = json.loads(subprocess.check_output([sys.executable, str(command)]))
        self.assertEqual(report["status"], "flagged_incomplete")
        self.assertEqual(report["summary"]["valid_predictions"], 40)
        self.assertEqual(report["run_id"], ARCHIVE.parent.name[4:])

    def test_directions_and_equalities(self):
        for key, (op, limit, role) in A.RULES.items():
            for delta in (-0.01, 0, 0.01):
                e = A.interpret_endpoint({key: limit + delta}, key)
                expected = delta > 0 if op == ">" else delta < 0
                self.assertEqual(e["pilot_crossed"], expected)
                self.assertEqual(e["status"], role if expected else "reported")

    def test_descriptors_and_substrates_are_context(self):
        r = example(CYP3A4_Substrate_CarbonMangels=0.9, MW=550, LogP=6.1,
                    CYP3A4_Veith=0.01, Pgp_Broccatelli=0.9)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(len(r["summary"]["context"]), 3)
        self.assertFalse(r["summary"]["review"])
        self.assertFalse(r["hard_gate"])
        self.assertEqual(A.ENDPOINTS["Pgp_Broccatelli"].domain, "transport")
        self.assertEqual(r["additional_descriptors"]["aromatic_ring_count"], 1)
        self.assertIn("fraction_csp3", r["additional_descriptors"])

    def test_full_report_with_no_crossing(self):
        data = {k: 0.5 if s.kind == "classification" else 1 for k, s in A.ENDPOINTS.items()}
        r = example(**data)
        self.assertEqual(r["status"], "diagnostic_clear")
        self.assertEqual(r["uncertainty"]["individual_intervals"], "unavailable")
        self.assertEqual(example(**dict(data, CYP3A4_Veith=0.8))["status"], "flagged")

    def test_invalid_values_do_not_cross(self):
        for key, value in [("hERG", -0.01), ("DILI", 1.01), ("PPBR_AZ", 101),
                           ("Lipinski", 5), ("tpsa", -1), ("stereo_centers", 2.4),
                           ("AMES", True), ("Half_Life_Obach", -3), ("VDss_Lombardo", -1),
                           ("Caco2_Wang", "bad"), ("logP", float("inf")), ("DILI", float("nan"))]:
            with self.subTest(key=key):
                entry = A.interpret_endpoint({key: value}, key)
                self.assertEqual(entry["status"], "invalid")
                self.assertIsNone(entry["pilot_crossed"])
                json.dumps(entry, allow_nan=False)

    def test_no_model_output(self):
        r = example(logP=2, hERG_drugbank_approved_percentile=99, novel_field=0.7,
                    DILI=None, AMES=" ", hERG=1.1)
        self.assertEqual(r["status"], "not_assessed")
        self.assertEqual(r["unmapped_columns"], ["novel_field"])
        self.assertEqual(r["summary"]["invalid"], ["hERG"])
        self.assertEqual(len(r["summary"]["missing"]), 50)
        self.assertEqual(r["summary"]["valid_predictions"], 0)

    def test_duplicate_aliases(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            example(molecular_weight=201, MW=200)

    def test_identity_schema_and_cardinality(self):
        df = pd.DataFrame([{"smiles": "COc1ccccc1", "hERG": 0.9}])
        for bad in [df.iloc[:0], pd.concat([df, df]), pd.concat([df, df], axis=1),
                    df.drop(columns="smiles"), df.assign(smiles="CCO")]:
            with self.assertRaises(ValueError):
                interpret(bad)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            interpret(df, version="unknown")

    def test_embedded_module(self):
        code, = [c for c in CELLS if c.startswith("%%writefile /kaggle/working/admet_interpretation.py")]
        self.assertEqual(code.split("\n", 1)[1], (SRC / "admet_interpretation.py").read_text())


@unittest.skipUnless(shutil.which("obabel"), "Open Babel required")
class ReportTests(NotebookFixture):
    def setUp(self):
        super().setUp()
        self.start("COc1ccccc1")
        self.execute('with F.stage("prefilter")')

    def predict(self, **values):
        class Model:
            def predict(self, smiles):
                return pd.DataFrame([values], index=smiles)
        stub = type("Stub", (), {"ADMETModel": Model, "__version__": "2.0.1"})
        with patch.dict(sys.modules, admet_ai=stub), patch("subprocess.check_output", return_value="test"):
            self.execute('with F.stage("admet")')

    def test_no_valid_predictions_stops_run(self):
        with self.assertRaisesRegex(RuntimeError, "No valid ADMET"):
            self.predict(hERG=1.2, molecular_weight=100)
        self.assertEqual(F.read_event("admet")["status"], "not_assessed")
        self.assertTrue((self.root / "FAILED.json").exists())
        self.assertFalse((self.root / "early_feedback_manifest.json").exists())

    def test_mismatch_and_reuse(self):
        self.predict(AMES=0.8, CYP3A4_Substrate_CarbonMangels=0.9)
        self.execute('with F.stage("admet")')
        event = F.read_event("admet")
        self.assertEqual(event["status"], "flagged_incomplete")
        self.assertEqual(event["summary"]["review"], ["AMES"])
        for name in ("admet_ai.csv", "admet_endpoints.csv", "admet_extended.csv",
                     "feedback_admet.json", "admet_interpretation.json"):
            path = self.root / "results" / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(RuntimeError, "Artifact changed"):
                F.verify_completed()
            path.write_bytes(original)
        path = self.root / "results/admet_interpretation.json"
        report = json.loads(path.read_text())
        report["parent_smiles"] = "CCO"
        P.write_json(path, report)
        manifest = self.root / "early_feedback_manifest.json"
        record = json.loads(manifest.read_text())
        record["files"]["results/admet_interpretation.json"] = P.digest(path)
        P.write_json(manifest, record)
        with self.assertRaisesRegex(RuntimeError, "WP2 identity"):
            F.verify_completed()

    @unittest.skipUnless(os.environ.get("WP2_LIVE") == "1", "Set WP2_LIVE=1 for real inference")
    def test_real_model_and_metadata(self):
        import admet_ai
        metadata = Path(admet_ai.__file__).parent / "resources/data/admet.csv"
        specs = pd.read_csv(metadata).set_index("id")
        self.assertEqual(set(A.ENDPOINTS), set(specs.index))
        for key, e in A.ENDPOINTS.items():
            row = specs.loc[key]
            self.assertEqual(e.minimum if e.minimum is not None else -float("inf"), row.minimum)
            self.assertEqual(e.maximum if e.maximum is not None else float("inf"), row.maximum)
            if e.kind != "descriptor":
                self.assertEqual(e.kind, row.task_type)
        self.execute('with F.stage("admet")')
        report = F.verify_admet(F.verify_completed())
        self.assertEqual(report["summary"]["missing"], [])
        self.assertEqual(report["summary"]["valid_descriptors"], 11)
        self.assertEqual(report["unmapped_columns"], [])
        self.assertEqual(len(report["reference_percentiles"]), 52)
        self.assertEqual(len(pd.read_csv(self.root / "results/admet_endpoints.csv")), 52)
        # Chemprop can warn about a singleton batch. Check the returned values
        # against a separate prediction that does not hit that loader condition.
        keys = [k for k, spec in A.ENDPOINTS.items() if spec.kind != "descriptor"]
        single = pd.read_csv(self.root / "results/admet_ai.csv").set_index("smiles")
        parent = report["parent_smiles"]
        self.assertEqual(single.index.tolist(), [parent])
        paired = self.ns["model"].predict(smiles=[parent, "CCO"])
        self.assertEqual(paired.index.tolist(), [parent, "CCO"])
        one = single.loc[parent, keys].to_numpy(dtype=float)
        two = paired.loc[parent, keys].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(one).all() and np.isfinite(two).all())
        np.testing.assert_allclose(one, two, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
