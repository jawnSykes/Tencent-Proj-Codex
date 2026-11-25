"""Download only the selected author-owned DAVIS sequences and annotations."""
from pathlib import Path
from davis_data import DavisArchive

SEQUENCES = ["dog", "camel", "elephant", "breakdance-flare"]
DESTINATION = Path("scenes/real-sources")


def main():
    archive = DavisArchive()
    for sequence in SEQUENCES:
        names = [entry.filename for entry in archive.members
                 if f"/{sequence}/" in entry.filename
                 and ("/JPEGImages/" in entry.filename or "/Annotations/" in entry.filename)
                 and entry.filename.endswith((".jpg", ".png"))]
        missing = [name for name in names if not (DESTINATION / name).is_file()]
        print(f"{sequence}: {len(names)} image/mask members, fetching {len(missing)}", flush=True)
        archive.fetch(missing, DESTINATION)
    archive.fetch(["DAVIS/README.md", "DAVIS/SOURCES.md"], DESTINATION)


if __name__ == "__main__":
    main()
