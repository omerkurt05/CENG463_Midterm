"""Download the two datasets used in this study into data/raw/.

Run from the project root:
    python src/download_data.py

Datasets
--------
1. Bank Marketing (UCI Machine Learning Repository, id 222; Moro et al., 2014).
   We use bank-full.csv (45,211 rows, 16 input variables, target "y").
2. California Housing, 1990 census version distributed with Geron's
   "Hands-On Machine Learning" (includes the categorical ocean_proximity column
   and genuine missing values in total_bedrooms).

The script is idempotent (existing files are not downloaded again) and
records SHA-256 checksums in data/raw/CHECKSUMS.txt so that the exact files
used can be cited in the report.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BANK_CSV, BANK_NAMES, DATA_RAW, HOUSING_CSV  # noqa: E402

BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
HOUSING_URLS = [
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    "https://github.com/ageron/data/raw/main/housing.tgz",  # fallback mirror
]


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CENG463 midterm)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def find_in_zip(data: bytes, filename: str) -> bytes | None:
    """Return the bytes of `filename` inside a zip archive, searching nested zips too.

    The UCI archive is a zip that contains further zips (bank.zip, bank-additional.zip),
    so a recursive search is needed.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        for name in names:
            if Path(name).name == filename and not name.startswith("__MACOSX"):
                return zf.read(name)
        for name in names:
            if name.lower().endswith(".zip"):
                found = find_in_zip(zf.read(name), filename)
                if found is not None:
                    return found
    return None


def find_in_tgz(data: bytes, filename: str) -> bytes | None:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.isfile() and Path(member.name).name == filename:
                return tf.extractfile(member).read()
    return None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_bank() -> None:
    if BANK_CSV.exists():
        print(f"[skip] {BANK_CSV.name} already present")
        return
    print(f"[download] {BANK_URL}")
    archive = fetch(BANK_URL)
    csv_bytes = find_in_zip(archive, "bank-full.csv")
    if csv_bytes is None:
        raise RuntimeError("bank-full.csv not found inside the UCI archive")
    BANK_CSV.write_bytes(csv_bytes)
    names_bytes = find_in_zip(archive, "bank-names.txt")
    if names_bytes is not None:
        BANK_NAMES.write_bytes(names_bytes)
    print(f"[ok] saved {BANK_CSV.name}")


def get_housing() -> None:
    if HOUSING_CSV.exists():
        print(f"[skip] {HOUSING_CSV.name} already present")
        return
    last_error: Exception | None = None
    for url in HOUSING_URLS:
        try:
            print(f"[download] {url}")
            payload = fetch(url)
            if url.endswith(".tgz"):
                payload = find_in_tgz(payload, "housing.csv")
                if payload is None:
                    raise RuntimeError("housing.csv not found inside housing.tgz")
            HOUSING_CSV.write_bytes(payload)
            print(f"[ok] saved {HOUSING_CSV.name}")
            return
        except Exception as exc:  # try the next mirror
            print(f"[warn] failed: {exc}")
            last_error = exc
    raise RuntimeError(f"Could not download housing.csv: {last_error}")


def summarize() -> None:
    """Print a first sanity check and write checksums (no preprocessing here)."""
    import pandas as pd

    bank = pd.read_csv(BANK_CSV, sep=";")
    housing = pd.read_csv(HOUSING_CSV)

    print("\n=== Bank Marketing ===")
    print(f"shape: {bank.shape}")
    print("target distribution:")
    print(bank["y"].value_counts().to_string())
    print(bank["y"].value_counts(normalize=True).round(4).to_string())

    print("\n=== California Housing ===")
    print(f"shape: {housing.shape}")
    print("missing values per column (non-zero only):")
    na = housing.isna().sum()
    print(na[na > 0].to_string())

    lines = []
    for p in (BANK_CSV, BANK_NAMES, HOUSING_CSV):
        if p.exists():
            lines.append(f"{sha256(p)}  {p.name}")
    (DATA_RAW / "CHECKSUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSHA-256 checksums written to data/raw/CHECKSUMS.txt:")
    print("\n".join(lines))


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    try:
        get_bank()
        get_housing()
    except Exception as exc:
        print(f"\n[error] {exc}")
        print(
            "Manual fallback: download the files in a browser and place them in data/raw/\n"
            f"  - {BANK_URL}  (take bank-full.csv and bank-names.txt from bank.zip inside)\n"
            f"  - {HOUSING_URLS[0]}"
        )
        sys.exit(1)
    summarize()


if __name__ == "__main__":
    main()
