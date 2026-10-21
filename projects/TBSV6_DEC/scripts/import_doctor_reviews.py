#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.data.doctor_feedback import build_consensus


def main() -> None:
    parser = argparse.ArgumentParser(description="Build conservative two-reader ROI consensus")
    parser.add_argument(
        "--reviewers-root", default="data/doctor_reviews/raw/reviewers"
    )
    parser.add_argument("--output", default="data/processed/doctor_reviews")
    parser.add_argument(
        "--trace-manifest",
        default="data/doctor_reviews/raw/published/trace_manifest.json",
    )
    parser.add_argument(
        "--published-root",
        default="data/doctor_reviews/raw/published",
    )
    args = parser.parse_args()
    summary = build_consensus(
        args.reviewers_root,
        args.output,
        trace_manifest=args.trace_manifest,
        published_root=args.published_root,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
