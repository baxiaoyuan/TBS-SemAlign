#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import requests

OFFICIAL_URL = (
    "https://raw.githubusercontent.com/LIA-DiTella/RIVA/main/"
    "Raw%20annotations%20and%20clustering/processed_annotations/processed.csv"
)
OFFICIAL_SHA256 = "1ed14c728dea1cb634bc6518d33c5eb62755cb1f2252b620792aedf46838fb14"
REQUIRED_FIELDS = {
    "image_filename",
    "nucleus_x",
    "nucleus_y",
    "class_annotated",
    "class_bethesda",
    "cluster_idx",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch official RIVA unique-cell annotations")
    parser.add_argument("--url", default=OFFICIAL_URL)
    parser.add_argument("--sha256", default=OFFICIAL_SHA256)
    parser.add_argument(
        "--output",
        default="data/raw/riva/extracted/annotations/processed.csv",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    digest = hashlib.sha256()
    with requests.get(args.url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
    observed = digest.hexdigest()
    if args.sha256 and observed.lower() != str(args.sha256).lower():
        raise RuntimeError(
            f"RIVA annotation checksum mismatch: expected {args.sha256}, observed {observed}"
        )
    os.replace(partial, output)
    with output.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"RIVA annotation fields are missing: {sorted(missing)}")
        rows = list(reader)
    images = {Path(str(row["image_filename"])).stem for row in rows}
    if len(rows) != 15_949 or len(images) != 959:
        raise RuntimeError(
            f"RIVA annotation census mismatch: rows={len(rows)}, images={len(images)}"
        )
    print(
        {
            "output": str(output.resolve()),
            "sha256": observed,
            "unique_cells": len(rows),
            "images": len(images),
        }
    )


if __name__ == "__main__":
    main()
