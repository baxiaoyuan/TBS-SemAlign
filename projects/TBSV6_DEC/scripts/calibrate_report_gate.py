#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from tbsv6.config import load_yaml
from tbsv6.reporting.calibration import calibrate_report_gate


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the strict report ROI gate")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--checkpoint", default="results/main/semproto/best.pt")
    parser.add_argument("--output", default="results/main/report_gate_calibration.json")
    args = parser.parse_args()
    result = calibrate_report_gate(load_yaml(args.config), args.checkpoint, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

