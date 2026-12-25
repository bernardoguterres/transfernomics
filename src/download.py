"""Download the Transfermarkt dataset snapshot used in this project.

Source: https://github.com/dcaribou/transfermarkt-datasets (snapshot of 6 July 2026).
The snapshot is kept in data/raw (CC0), so only missing files are fetched. They come from the project's public R2
bucket and are compared with the SHA-256 checksums of the
snapshot in data/raw/CHECKSUMS.txt. The bucket is not versioned, so a mismatch means that its files are
no longer the snapshot used in the report.

That snapshot has no transfers for almost every player last seen in its competitions before 2023/24. Their
careers come from a second public Transfermarkt dataset with the same player and club ids,
https://github.com/salimt/football-datasets, at a fixed commit (transfer_history.csv, October 2025, 81 MB).

Usage:  python src/download.py            (exit code 1 if a file differs from the snapshot)
        python src/download.py --update   (accept the files and rewrite CHECKSUMS.txt)
"""
import hashlib
import pathlib
import sys
import urllib.request

BASE = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TABLES = ["transfers", "clubs", "competitions", "players"]
HISTORY = ("https://media.githubusercontent.com/media/salimt/football-datasets/"
           "da9227e1f42baf74561324290dbf1ad2e3c00edd/datalake/transfermarkt/transfer_history/transfer_history.csv")
FILES = {f"{t}.csv.gz": f"{BASE}/{t}.csv.gz" for t in TABLES} | {"transfer_history.csv": HISTORY}
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, url in FILES.items():
        dest = RAW / name
        if not dest.exists():
            print(f"downloading {name} ...")
            # The bucket rejects Python's default user agent, so send a generic one.
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
                f.write(r.read())
        lines.append(f"{sha256(dest)}  {dest.name}")
        print(lines[-1])
    sums = RAW / "CHECKSUMS.txt"
    if "--update" in sys.argv or not sums.exists():
        sums.write_text("\n".join(lines) + "\n")
    elif sums.read_text().splitlines() != lines:
        sys.exit("ERROR: the files differ from the snapshot in data/raw/CHECKSUMS.txt")


if __name__ == "__main__":
    main()
