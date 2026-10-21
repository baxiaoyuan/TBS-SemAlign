#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tbsv6.config import load_yaml
from tbsv6.data.download import DatasetDownloader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download licensed TBSV6 public datasets")
    parser.add_argument("--config", default="configs/data_sources.yaml")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--datasets", nargs="+", default=["cccid_v2", "riva"])
    parser.add_argument("--connections", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = load_yaml(args.config)["sources"]
    downloader = DatasetDownloader(args.raw_root)
    for name in args.datasets:
        if name not in catalog:
            raise KeyError(f"Unknown dataset: {name}")
        source = catalog[name]
        transport = source.get("transport")
        if transport == "zenodo":
            paths = downloader.download_zenodo(
                name,
                int(source["record_id"]),
                source["files"],
                connections=args.connections,
            )
            print(f"{name}: downloaded {len(paths)} files under {Path(args.raw_root) / name}")
        elif transport == "mendeley_public_zip":
            path = downloader.download_mendeley_public_zip(
                name,
                str(source["dataset_id"]),
                int(source["version"]),
                connections=args.connections,
            )
            print(f"{name}: downloaded {path}")
        elif transport == "kaggle_public_zip":
            path = downloader.download_kaggle_public_zip(
                name,
                str(source["owner"]),
                str(source["slug"]),
                int(source["version"]),
                connections=args.connections,
            )
            print(f"{name}: downloaded {path}")
        else:
            page = source.get("page") or f"https://doi.org/{source.get('doi')}"
            print(f"{name}: accept the source licence and download from {page}")
            print(
                f"Register the archive with: python scripts/register_manual_dataset.py --dataset {name} --archive /path/to/archive"
            )


if __name__ == "__main__":
    main()
