#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from tbsv6.data.indexing import index_dataset, summarize
from tbsv6.data.schema import save_records
from tbsv6.io import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the provenance-preserving TBSV6 manifest")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output", default="data/interim/manifests/all.jsonl")
    args = parser.parse_args()
    all_records = []
    raw_root = Path(args.raw_root)
    for dataset in args.datasets:
        root = raw_root / dataset / "extracted"
        if not root.exists():
            raise FileNotFoundError(root)
        records = index_dataset(dataset, root)
        if not records:
            raise RuntimeError(f"{dataset} produced zero records; inspect {root}")
        all_records.extend(records)
        print(dataset, summarize(records))
    count = save_records(args.output, all_records)
    summary = summarize(all_records)
    summary["manifest"] = str(Path(args.output).resolve())
    atomic_write_json(Path(args.output).with_suffix(".summary.json"), summary)
    print(f"wrote {count} records: {summary}")


if __name__ == "__main__":
    main()

