#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.training.engine import train_semproto


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--output", default="results/main/semproto")
    args = parser.parse_args()
    print(json.dumps(train_semproto(load_yaml(args.config), args.output), indent=2))


if __name__ == "__main__":
    main()

