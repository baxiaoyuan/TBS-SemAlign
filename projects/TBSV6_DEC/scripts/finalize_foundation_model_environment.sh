#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
PACKAGE_ROOT="$PROJECT_ROOT/.foundation_packages_20260909_v4"

cd "$PROJECT_ROOT"
if [[ ! -d "$PACKAGE_ROOT/clip" || ! -d "$PACKAGE_ROOT/timm" ]]; then
  echo "Expected partially prepared package root is missing."
  exit 1
fi
if [[ -e "$PACKAGE_ROOT/requirements.freeze.txt" ]]; then
  echo "Environment identity already exists; refusing to overwrite it."
  exit 1
fi

python -m pip install --index-url https://pypi.org/simple \
  --target "$PACKAGE_ROOT" --no-deps "regex==2024.11.6"

PYTHONPATH="$PACKAGE_ROOT:$PROJECT_ROOT" python - <<'PY'
import clip
import ftfy
import regex
import timm
import torch

assert timm.__version__ == "1.0.7", timm.__version__
assert ftfy.__version__ == "6.3.1", ftfy.__version__
assert regex.__version__ == "2.5.148", regex.__version__
print({
    "torch": torch.__version__,
    "timm": timm.__version__,
    "ftfy": ftfy.__version__,
    "regex": regex.__version__,
    "clip_module": clip.__file__,
})
PY

python -m pip freeze --path "$PACKAGE_ROOT" \
  > "$PACKAGE_ROOT/requirements.freeze.txt"
sha256sum "$PACKAGE_ROOT/requirements.freeze.txt" \
  > "$PACKAGE_ROOT/requirements.freeze.txt.sha256"
