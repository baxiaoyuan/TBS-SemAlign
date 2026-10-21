#!/usr/bin/env python3
"""Create hash-bound run configs for UniCAS and fixed CLIP text anchors."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import yaml


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_yaml(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        temporary = handle.name
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("unicas", "generic-text"), required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    template = Path(args.template).resolve()
    asset = Path(args.asset).resolve()
    output = Path(args.output).resolve()
    if not asset.is_file() or asset.stat().st_size == 0:
        raise FileNotFoundError(f"Missing non-empty registered asset: {asset}")
    with template.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    digest = file_sha256(asset)

    if args.kind == "unicas":
        encoder = config["feature_encoder"]
        if encoder.get("expected_weight_sha256") != "REQUIRED_BEFORE_SERVER_RUN":
            raise RuntimeError("UniCAS template is not in its registered placeholder state")
        encoder["checkpoint_path"] = str(asset)
        encoder["expected_weight_sha256"] = digest
    else:
        stage = config["semalign"]
        if stage.get("text_anchor_sha256") != "REPLACE_AFTER_BUILD":
            raise RuntimeError("Generic-text template is not in its registered placeholder state")
        stage["text_anchor_path"] = str(asset)
        stage["text_anchor_sha256"] = digest

    atomic_yaml(output, config)
    print(yaml.safe_dump({"output": str(output), "asset_sha256": digest}, sort_keys=False))


if __name__ == "__main__":
    main()
