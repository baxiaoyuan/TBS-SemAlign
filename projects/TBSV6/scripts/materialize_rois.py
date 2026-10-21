#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.inference.materialize import materialize_rois


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize traceable, segmented ROI bags")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--quality-config", default="configs/quality_gate.yaml")
    parser.add_argument("--locator", default="results/main/locator/best.pt")
    parser.add_argument("--segmenter", default="results/main/segmenter/best.pt")
    parser.add_argument("--output", default="data/processed/rois")
    args = parser.parse_args()
    summary = materialize_rois(
        load_yaml(args.config),
        load_yaml(args.quality_config),
        args.locator,
        args.segmenter,
        args.output,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
