"""Download real handwriting datasets (writer-labeled) from Zenodo.

Datasets:
  - CVL cropped pages  (310 writers, 5-7 pages each; CC-BY-NC-4.0,
    non-commercial research only)          zenodo.org/records/1492267
  - CERUG-EN word images (105 writers; CC-BY-4.0)
  - Firemaker word images (250 writers; CC-BY-4.0)
                                           zenodo.org/records/13258163

These are used to calibrate/evaluate on REAL handwriting in addition to
the font-based synthetic writers. Files land in datasets/ (not committed
to git).

Usage:  python3 scripts/download_datasets.py [--skip-cvl]
"""
import argparse
import os
import ssl
import sys
import tarfile
import urllib.request
import zipfile

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "datasets")

FILES = [
    ("https://zenodo.org/records/1492267/files/cvl-database-cropped-1-1.zip?download=1",
     "cvl-cropped.zip", "cvl"),
    ("https://zenodo.org/records/13258163/files/CERUG-EN-train-images.tar.gz?download=1",
     "CERUG-EN-train-images.tar.gz", "cerug"),
    ("https://zenodo.org/records/13258163/files/CERUG-EN-test-images.tar.gz?download=1",
     "CERUG-EN-test-images.tar.gz", "cerug"),
    ("https://zenodo.org/records/13258163/files/Firemaker-train-images.tar.gz?download=1",
     "Firemaker-train-images.tar.gz", "firemaker"),
    ("https://zenodo.org/records/13258163/files/Firemaker-test-images.tar.gz?download=1",
     "Firemaker-test-images.tar.gz", "firemaker"),
]


def download(url: str, target: str):
    if os.path.exists(target) and os.path.getsize(target) > 1 << 20:
        return
    print(f"downloading {os.path.basename(target)} ...")
    with urllib.request.urlopen(url, context=SSL_CTX, timeout=120) as resp:
        with open(target, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)


def extract(path: str):
    marker = path + ".extracted"
    if os.path.exists(marker):
        return
    print(f"extracting {os.path.basename(path)} ...")
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(DEST)
    else:
        with tarfile.open(path) as t:
            t.extractall(DEST, filter="data")
    open(marker, "w").close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-cvl", action="store_true",
                    help="skip the 1.2 GB CVL download")
    args = ap.parse_args()
    os.makedirs(DEST, exist_ok=True)
    for url, fname, tag in FILES:
        if args.skip_cvl and tag == "cvl":
            continue
        target = os.path.join(DEST, fname)
        try:
            download(url, target)
            extract(target)
        except Exception as e:
            print(f"FAIL {fname}: {e}", file=sys.stderr)
    print("done.")


if __name__ == "__main__":
    main()
