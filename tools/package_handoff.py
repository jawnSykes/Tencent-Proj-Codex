"""Create a source/docs/media handoff ZIP from an explicit allowlist; no installed dependencies."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def collect_files(root):
    root = Path(root).resolve()
    policy = json.loads((root / "distribution.json").read_text())
    candidates = []
    for name in policy["rootFiles"]:
        candidate = root / name
        if not candidate.is_file():
            raise ValueError(f"Missing distribution file: {name}")
        candidates.append(candidate)
    for name in policy["directories"]:
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Missing or linked distribution directory: {name}")
        for candidate in directory.rglob("*"):
            relative = candidate.relative_to(root)
            if any(part in policy["excludedComponents"] for part in relative.parts):
                continue
            if candidate.is_symlink():
                raise ValueError(f"Symbolic links are not exported: {relative}")
            if candidate.is_file():
                candidates.append(candidate)
    files = []
    for candidate in sorted(set(candidates)):
        relative = candidate.relative_to(root)
        if any(fnmatch.fnmatch(part, pattern) for part in relative.parts for pattern in policy["forbiddenPatterns"]):
            raise ValueError(f"Private-looking file inside distribution allowlist: {relative}")
        if any(fnmatch.fnmatch(candidate.name, pattern) for pattern in policy["skipPatterns"]):
            continue
        if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
            raise ValueError(f"Distribution file escapes source root: {relative}")
        files.append((relative.as_posix(), candidate))
    return policy, files


def package(root=ROOT, output=None):
    root = Path(root).resolve()
    output = Path(output) if output else root / "releases/grounded-handoff.zip"
    policy, files = collect_files(root)
    manifest = {
        "formatVersion": 1, "project": policy["project"],
        "originalCodeLicense": "UNLICENSED; no open-source license selected",
        "realDemoMediaLicense": "CC BY-NC 4.0; see LICENSING.md and THIRD_PARTY.md",
        "excludedComponents": policy["excludedComponents"],
        "files": [{"path": name, "bytes": source.stat().st_size, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()} for name, source in files],
    }
    metadata = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        entries = [(name, source.read_bytes()) for name, source in files] + [("HANDOFF_MANIFEST.json", metadata)]
        for name, data in sorted(entries):
            info = zipfile.ZipInfo(f"{policy['project']}/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3; info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n")
    output.with_suffix(".manifest.json").write_bytes(metadata)
    return {"archive": str(output), "files": len(files), "bytes": output.stat().st_size, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(output=args.output), indent=2))


if __name__ == "__main__":
    main()
