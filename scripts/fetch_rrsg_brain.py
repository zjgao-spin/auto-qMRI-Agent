#!/usr/bin/env python3
"""Download the public RRSG radial brain HDF5 and check its md5.

The file is CC-BY-4.0, Zenodo DOI 10.5281/zenodo.3975887. This script fetches
only ``rawdata_brain_radial_96proj_12ch.h5``. It does not fetch the heart,
cardiac, or spiral files. The HDF5 is written under ``data/rrsg/`` and is
gitignored. It is not a ground-truth image and not an official qMRI map.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_qmri.recon.rrsg_brain import FILE_BYTES, FILE_MD5, FILE_NAME, FILE_URL, file_md5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "data" / "rrsg" / FILE_NAME,
        help="Where to write the brain HDF5",
    )
    args = parser.parse_args()
    dest = args.dest
    if dest.is_file():
        digest = file_md5(dest)
        size = dest.stat().st_size
        if digest == FILE_MD5 and size == FILE_BYTES:
            print(f"already present {dest} md5 {digest}")
            return 0
        print(
            f"{dest} is present but md5 {digest} size {size} does not match "
            f"{FILE_MD5} and {FILE_BYTES} bytes. It was not overwritten."
        )
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".partial")
    print(f"fetch {FILE_URL}")
    urllib.request.urlretrieve(FILE_URL, temporary)
    digest = file_md5(temporary)
    size = temporary.stat().st_size
    if digest != FILE_MD5 or size != FILE_BYTES:
        temporary.unlink(missing_ok=True)
        print(f"download md5 {digest} size {size} does not match {FILE_MD5} and {FILE_BYTES}")
        return 1
    temporary.replace(dest)
    print(f"wrote {dest} md5 {digest} bytes {size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
