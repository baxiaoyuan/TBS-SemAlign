#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.reporting.generator import generate_report_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the gated 4x50 TBS report pool")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default="results/main/semproto/best.pt")
    parser.add_argument("--roi-manifest", default="data/processed/rois/roi_manifest.jsonl")
    parser.add_argument("--output", default="results/reports/strict_4x50")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Evaluate per-class report capacity without rendering HTML or enforcing the quota.",
    )
    args = parser.parse_args()
    result = generate_report_pool(
        load_yaml(args.config),
        args.checkpoint,
        args.roi_manifest,
        args.output,
        audit_only=args.audit_only,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
