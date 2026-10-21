#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tbsv6.config import load_yaml
from tbsv6.evaluation.equal_supervision import audit_equal_supervision_configs
from tbsv6.io import atomic_write_json


DEFAULT_CONFIGS = (
    "configs/equal_supervision_flat_multitask_independent.yaml",
    "configs/equal_supervision_hierarchical_independent_heads.yaml",
    "configs/equal_supervision_hierarchical_learned_prototypes.yaml",
    "configs/equal_supervision_hierarchical_learned_prototypes_dec.yaml",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit the four fully resolved equal-supervision configurations"
    )
    parser.add_argument("--configs", nargs=4, default=list(DEFAULT_CONFIGS))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    configs = [load_yaml(path) for path in args.configs]
    result = audit_equal_supervision_configs(configs)
    result["config_paths"] = [str(Path(path).resolve()) for path in args.configs]
    if args.output:
        atomic_write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
