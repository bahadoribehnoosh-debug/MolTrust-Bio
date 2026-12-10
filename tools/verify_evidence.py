"""Offline consistency checks for the recorded MolTrust pilot; no scientific validation."""
from pathlib import Path, PurePosixPath
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "afecfbc0820f40e3a0f8ed53ad591ce3"
RUN = ROOT / "evidence" / ("run_" + RUN_ID)
ROUND = RUN / "round_01"
EXPECTED = {
    "contacts_manifest.json", "control_manifest.json", "docking_manifest.json",
    "early_feedback_manifest.json", "generation_manifest.json", "prefilter_complete.json",
    "rdkit_complete.json", "resistance_manifest.json", "triage_manifest.json",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    require(RUN.is_dir(), "Recorded run directory missing")
    require(not any(RUN.rglob("FAILED.json")), "Failure record found")
    observed = {p.name for p in ROUND.glob("*.json") if p.name.endswith(("_manifest.json", "_complete.json"))}
    require(observed == EXPECTED, "Manifest inventory mismatch")
    count = 0
    unique = set()
    for name in sorted(EXPECTED):
        manifest = json.loads((ROUND / name).read_text())
        require(manifest["run_id"] == RUN_ID and manifest["round_dir"] == "round_01", f"{name}: run identity mismatch")
        require(isinstance(manifest["files"], dict) and manifest["files"], f"{name}: empty or invalid file map")
        for rel, expected in manifest["files"].items():
            part = PurePosixPath(rel)
            require(not part.is_absolute() and ".." not in part.parts and "\\" not in rel, f"Unsafe path: {rel}")
            f = (ROUND / rel).resolve()
            require(f.is_relative_to(ROUND.resolve()), f"Path escapes round: {rel}")
            require(f.is_file() and f.stat().st_size > 0, f"Missing or empty: {rel}")
            require(digest(f) == expected, f"Hash mismatch: {name}: {rel}")
            count += 1
            unique.add(f)
        print(f"PASS {name}: {len(manifest['files'])} hash references")
    require(count == 66 and len(unique) == 43, "Recorded reference counts differ")
    for source, artifact in (("run_llamole.py", "generation_script.py"), ("release_checks.py", "release_checks.py")):
        require((ROOT / "src/moltrust" / source).read_bytes() == (ROUND / artifact).read_bytes(), f"Source mismatch: {source}")
        print(f"PASS extracted source: {source}")
    print(f"PASS: {count} hash references, {len(unique)} distinct files, {len(EXPECTED)} manifests")
    print("Checks establish consistency with the supplied manifests, not external authenticity or scientific validity.")


if __name__ == "__main__":
    main()
