#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.evaluation.run import evaluate_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate diagnosis, localization, segmentation, and explanation")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--locator", default="results/main/locator/best.pt")
    parser.add_argument("--segmenter", default="results/main/segmenter/best.pt")
    parser.add_argument("--semproto", default="results/main/semproto/best.pt")
    parser.add_argument("--output", default="results/main/metrics.json")
    args = parser.parse_args()
    result = evaluate_all(
        load_yaml(args.config), args.locator, args.segmenter, args.semproto, args.output
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

