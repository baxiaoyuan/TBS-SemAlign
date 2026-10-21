#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
PACKAGE_ROOT="$PROJECT_ROOT/.foundation_packages_20260909_v4"
CLIP_REVISION="d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"

cd "$PROJECT_ROOT"

if [[ -e "$PACKAGE_ROOT" ]]; then
  echo "Foundation-model package root already exists; refusing reuse: $PACKAGE_ROOT"
  exit 1
fi

python -m pip install --index-url https://pypi.org/simple \
  --target "$PACKAGE_ROOT" --no-deps \
  "timm==1.0.7" "ftfy==6.3.1"
python -m pip install --target "$PACKAGE_ROOT" --no-deps \
  "https://codeload.github.com/openai/CLIP/zip/$CLIP_REVISION"

PYTHONPATH="$PACKAGE_ROOT:$PROJECT_ROOT" python - <<'PY'
import clip
import timm
import torch

assert timm.__version__ == "1.0.7", timm.__version__
print({
    "torch": torch.__version__,
    "timm": timm.__version__,
    "clip_module": clip.__file__,
})
PY

PYTHONPATH="$PACKAGE_ROOT:$PROJECT_ROOT" python -m pip freeze \
  > "$PACKAGE_ROOT/requirements.freeze.txt"
sha256sum "$PACKAGE_ROOT/requirements.freeze.txt" \
  > "$PACKAGE_ROOT/requirements.freeze.txt.sha256"
