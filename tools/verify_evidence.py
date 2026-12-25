"""Standard-library verifier for the Fixed7 archive or an extracted WP3 run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/moltrust"))
from reproducibility import REPORT, audit, digest, inventory, read, require, verify_run

INDEX = ROOT / "tools/fixed7-inventory.json"
RUN_ID = "afecfbc0820f40e3a0f8ed53ad591ce3"
RUN = ROOT / "evidence" / ("run_" + RUN_ID)


def fixed7(run=RUN):
    index = read(INDEX)
    require(index["run_id"] == RUN_ID and len(index["files"]) == 55, "Invalid Fixed7 inventory")
    require(not (run / REPORT).exists(), "Unexpected report in historical archive")
    files = inventory(run)
    for name in sorted(files.keys() | index["files"].keys()):
        require(files.get(name) == index["files"].get(name), f"Fixed7 file mismatch: {name}")
    result = audit(run, RUN_ID, files, historical=True)
    require((result["references"], result["distinct_references"]) == (66, 43),
            "Recorded reference counts differ")
    for source, artifact in (("run_llamole.py", "generation_script.py"),
                             ("release_checks.py", "release_checks.py")):
        require(digest(ROOT / "src/moltrust" / source) == files["round_01/" + artifact],
                f"Source mismatch: {source}")
    require(digest(ROOT / "notebooks/hiv_pipeline_fixed7_corrected.ipynb") ==
            index["notebook_sha256"], "Historical notebook changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Extracted WP3 directory named with its run ID")
    parser.add_argument("--json", action="store_true", help="Write machine-readable results to stdout")
    args = parser.parse_args()
    try:
        result = fixed7() if args.run is None else verify_run(args.run)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}) if args.json else f"FAIL: {exc}")
        return 1
    if args.json:
        print(json.dumps({"status": "passed", **result}, indent=2))
    else:
        for name, count in result["manifests"].items():
            print(f"PASS {name}: {count} hash references")
        print(f"PASS: {result['references']} hash references, {result['distinct_references']} "
              f"distinct files, {len(result['manifests'])} manifests")
        print(f"PASS: {result['inventory_files']} files in the complete run inventory")
        print("Offline consistency only. Authenticity and scientific validity remain unverified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
