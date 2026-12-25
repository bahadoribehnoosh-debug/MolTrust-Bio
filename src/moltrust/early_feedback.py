"""Single-pass audit feedback. No prompt rewriting or automatic regeneration."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json, traceback
import provenance as P


def read_event(stage):
    e = json.loads((P.work() / 'results' / f'feedback_{stage}.json').read_text())
    if e['run_id'] != P.session().name or e['round_dir'] != P.work().name or e['stage'] != stage:
        raise RuntimeError('Feedback identity mismatch')
    return e


@contextmanager
def stage(name, generated_smiles=None):
    dst = P.work() / 'results' / f'feedback_{name}.json'
    if dst.exists() or (P.work() / 'FAILED.json').exists():
        raise RuntimeError('Stage already attempted or run failed; start a fresh run')
    event = dict(run_id=P.session().name, round_dir=P.work().name,
                 stage=name, generated_smiles=generated_smiles, status='running',
                 started_at=datetime.now(timezone.utc).isoformat())
    P.write_json(dst, event)
    try:
        yield event
        if event['status'] not in ('passed', 'diagnostic_clear', 'flagged', 'flagged_incomplete', 'incomplete', 'not_assessed'):
            raise RuntimeError('Stage did not report an explicit completed status')
    except Exception as exc:
        if event['status'] not in ('rejected', 'not_assessed', 'preparation_failed'):
            event['status'] = 'calculation_failed'
        event['error_type'] = type(exc).__name__
        event['error'] = str(exc)
        event['traceback'] = traceback.format_exc()
        event['next_action'] = ('Review the recorded structural or preparation failure before another attempt.'
                                if event['status'] in ('rejected', 'preparation_failed') else
                                'Investigate the failed or incomplete computation; do not infer a molecular liability from a software error.')
        event['finished_at'] = datetime.now(timezone.utc).isoformat()
        P.write_json(dst, event)
        P.write_json(P.work() / 'FAILED.json', dict(stage=name, status=event['status'], error=str(exc)))
        print(f"{name}: {event['status']} — {exc}; recorded in {dst}")
        raise
    else:
        event['finished_at'] = datetime.now(timezone.utc).isoformat()
        P.write_json(dst, event)
        print(f"{name}: {event['status']}; recorded in {dst}")


def verify_admet(manifest):
    """Check report identity, completeness and agreement with recorded feedback."""
    import admet_interpretation as A

    required = {"results/" + name for name in (
        "admet_ai.csv", "admet_extended.csv", "admet_endpoints.csv",
        "admet_interpretation.json", "feedback_admet.json")}
    if not required.issubset(manifest["files"]):
        raise RuntimeError("Missing WP2 evidence")
    report = json.loads((P.work() / "results/admet_interpretation.json").read_text())
    event = read_event("admet")
    if (report["parent_smiles"] != manifest["parent_smiles"]
            or report["parent_smiles"] != P.verify("triage_manifest.json")["parent_smiles"]
            or report["run_id"] != P.session().name or report["round_dir"] != P.work().name
            or report["policy"] != A.POLICY or report["source_schema"] != A.SCHEMA
            or report["model_version"] != A.MODEL_VERSION
            or report["hard_gate"] is not False or event["hard_gate"] is not False
            or any(report[k] != event[k] for k in ("status", "summary", "policy", "model_version"))
            or report["summary"]["valid_predictions"] < 1
            or [e["endpoint"] for e in report["endpoints"]] != list(A.ENDPOINTS)):
        raise RuntimeError("WP2 identity, policy or summary mismatch")
    return report


def verify_completed():
    if (P.work() / 'FAILED.json').exists():
        raise RuntimeError('Early stage failed; downstream results not valid')
    m = P.verify('early_feedback_manifest.json')
    verify_quality()
    verify_admet(m)
    generated = P.one_generated()['smiles']
    for stage_name in ('rdkit', 'prefilter', 'admet'):
        e = read_event(stage_name)
        allowed = {"rdkit": {"passed"}, "prefilter": {"diagnostic_clear", "flagged"}, "admet": {"diagnostic_clear", "flagged", "flagged_incomplete", "incomplete"}}
        if e.get("status") not in allowed[stage_name]:
            raise RuntimeError(f"Early feedback stage {stage_name} not completed")
        if e['generated_smiles'] != generated or e.get('parent_smiles') != m['parent_smiles']:
            raise RuntimeError('Early feedback molecule mismatch')
    return m


def verify_quality():
    """Require the sealed WP1 report and its triage inputs for new runs."""
    m = P.verify("prefilter_complete.json")
    required = {"results/chemical_quality.json", "triage/lig000.sdf",
                "triage/lig000.pdbqt", "results/feedback_prefilter.json"}
    if not required.issubset(m["files"]):
        raise RuntimeError("Missing WP1 evidence")
    report = json.loads((P.work() / "results/chemical_quality.json").read_text())
    event = read_event("prefilter")
    if (report["generated_smiles"] != P.one_generated()["smiles"]
            or report["parent_smiles"] != P.verify("triage_manifest.json")["parent_smiles"]
            or report["run_id"] != P.session().name or report["round_dir"] != P.work().name
            or report["triage_sdf"]["status"] not in {"match", "stereo_added_in_preparation"}
            or report["decision"] != "retained" or event["decision"] != report["decision"]
            or report["prefilter"] != event["status"]):
        raise RuntimeError("WP1 identity or decision mismatch")
    return report
