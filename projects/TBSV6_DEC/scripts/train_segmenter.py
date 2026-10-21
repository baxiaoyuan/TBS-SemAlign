#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.training.engine import train_segmenter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output", default="results/main/segmenter")
    args = parser.parse_args()
    print(json.dumps(train_segmenter(load_yaml(args.config), args.output), indent=2))


if __name__ == "__main__":
    main()

