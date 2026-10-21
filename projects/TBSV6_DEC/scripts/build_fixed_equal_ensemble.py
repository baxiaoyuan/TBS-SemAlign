#!/usr/bin/env python3
"""Build an aligned, fixed equal-weight prediction ensemble without selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_dec_ensemble import _ensemble_rows, _load_aligned
from tbsv6.io import atomic_write_jsonl, file_digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.predictions) < 2:
        raise ValueError("At least two prediction files are required")

    members = _load_aligned(args.predictions)
    indices = tuple(range(len(members)))
    rows = _ensemble_rows(members, indices)
    written = atomic_write_jsonl(args.output, rows)
    result = {
        "protocol": "fixed_equal_weight_all_members",
        "member_paths": [str(Path(path).resolve()) for path in args.predictions],
        "member_sha256": [file_digest(path) for path in args.predictions],
        "output": str(Path(args.output).resolve()),
        "output_sha256": file_digest(args.output),
        "records": int(written),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
