"""Verify the handoff ZIP's payload hashes and reject host/private/cache files."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile


def verify(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Archive contains duplicate members.")
        manifest_name = "grounded/HANDOFF_MANIFEST.json"
        manifest = json.loads(archive.read(manifest_name))
        policy = json.loads(archive.read("grounded/distribution.json"))
        expected = {"grounded/" + entry["path"]: entry for entry in manifest["files"]}
        if set(names) != set(expected) | {manifest_name}:
            raise ValueError("Archive contents do not match its manifest.")
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            if member.is_absolute() or ".." in member.parts or "\\" in info.filename or member.parts[0] != "grounded":
                raise ValueError(f"Unsafe archive member: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive contains a symbolic link.")
            if any(part in policy["excludedComponents"] for part in member.parts):
                raise ValueError(f"Local/private directory leaked: {info.filename}")
            if any(fnmatch.fnmatch(part, pattern) for part in member.parts for pattern in policy["forbiddenPatterns"]):
                raise ValueError(f"Private-looking member: {info.filename}")
            if info.filename != manifest_name:
                data = archive.read(info.filename); expected_entry = expected[info.filename]
                if len(data) != expected_entry["bytes"] or hashlib.sha256(data).hexdigest() != expected_entry["sha256"]:
                    raise ValueError(f"Payload hash mismatch: {info.filename}")
    return {"verified": True, "payloadFiles": len(expected), "archiveBytes": Path(path).stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("archive", type=Path)
    args = parser.parse_args(); print(json.dumps(verify(args.archive), indent=2))
