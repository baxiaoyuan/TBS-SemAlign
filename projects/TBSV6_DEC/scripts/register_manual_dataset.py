#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from tbsv6.config import load_yaml
from tbsv6.io import file_digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a manually licensed dataset archive")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--config", default="configs/data_sources.yaml")
    args = parser.parse_args()
    sources = load_yaml(args.config)["sources"]
    if args.dataset not in sources:
        raise KeyError(f"Unknown dataset {args.dataset}")
    source = Path(args.archive).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    destination_dir = Path(args.raw_root) / args.dataset / "archives"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    shutil.copy2(source, destination)
    receipt = {
        "dataset": args.dataset,
        "source_catalog": sources[args.dataset],
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "filename": destination.name,
        "size": destination.stat().st_size,
        "sha256": file_digest(destination),
        "licence_accepted_by_operator": True,
    }
    (destination_dir / "registration.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(destination)


if __name__ == "__main__":
    main()

