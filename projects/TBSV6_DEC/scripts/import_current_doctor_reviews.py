from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.data.doctor_feedback_v2 import build_current_doctor_consensus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-root", required=True)
    parser.add_argument("--reviews-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    summary = build_current_doctor_consensus(
        args.reports_root, args.reviews_root, args.output_root
    )
    print(summary)


if __name__ == "__main__":
    main()
