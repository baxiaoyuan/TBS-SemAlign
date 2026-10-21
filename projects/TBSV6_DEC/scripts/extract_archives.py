#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tbsv6.data.download import extract_archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely extract registered dataset archives")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()
    root = Path(args.raw_root)
    for dataset in args.datasets:
        archive_dir = root / dataset / "archives"
        output = root / dataset / "extracted"
        archives = [
            path
            for path in sorted(archive_dir.iterdir())
            if path.is_file() and path.suffix.lower() in {".zip", ".tar", ".gz", ".tgz"}
        ]
        if not archives:
            raise FileNotFoundError(f"No archive found in {archive_dir}")
        total = 0
        for archive in archives:
            total += extract_archive(archive, output)
        print(f"{dataset}: extracted {total} members into {output}")


if __name__ == "__main__":
    main()

