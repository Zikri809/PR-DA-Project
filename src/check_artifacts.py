"""Check the large run files that live on the shared Drive folder against artifacts_manifest.json.

Weights and predictions are not in git (AGENTS.md rule 4). The manifest lists each file by its path under
results/, with its size and SHA-256. Paths are the same in Drive and in the repo.

  python src/check_artifacts.py                          # check every file in the manifest
  python src/check_artifacts.py --update RUN [RUN ...]   # add or refresh the files of finished runs
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = ROOT / "artifacts_manifest.json"
PATTERNS = ("weights/*.pt", "**/predictions.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load() -> dict:
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"drive_folder": "", "files": {}}


def save(manifest: dict) -> None:
    manifest["files"] = dict(sorted(manifest["files"].items()))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def run_files(run: Path) -> list[Path]:
    return sorted({path for pattern in PATTERNS for path in run.glob(pattern) if path.is_file()})


def update(runs: list[str]) -> int:
    manifest = load()
    for name in runs:
        run = Path(name).resolve()
        if not run.is_dir() or RESULTS not in run.parents:
            print(f"Not a run folder under results/: {name}", file=sys.stderr)
            return 1
        files = run_files(run)
        if not files:
            print(f"No weights or predictions found in {name}", file=sys.stderr)
            return 1
        for path in files:
            key = path.relative_to(RESULTS).as_posix()
            manifest["files"][key] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
            print(f"recorded {key}")
    save(manifest)
    return 0


def check() -> int:
    manifest = load()
    problems = 0
    for key, entry in manifest["files"].items():
        path = RESULTS / key
        if not path.is_file():
            print(f"MISSING  {key}  (download it from the Drive folder)")
            problems += 1
        elif path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            print(f"CHANGED  {key}  (does not match the manifest, get the Drive copy or run --update if you retrained)")
            problems += 1
    listed = set(manifest["files"])
    for run in sorted(RESULTS.glob("*/*")):
        if run.parent.name == "smoke" or not run.is_dir():
            continue
        for path in run_files(run):
            key = path.relative_to(RESULTS).as_posix()
            if key not in listed:
                print(f"UNLISTED {key}  (finished run? upload it, then run --update)")
    print(f"{len(manifest['files']) - problems} of {len(manifest['files'])} listed files are present and match")
    return 1 if problems else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update", nargs="+", metavar="RUN", help="record files of these finished run folders")
    args = parser.parse_args()
    sys.exit(update(args.update) if args.update else check())


if __name__ == "__main__":
    main()
