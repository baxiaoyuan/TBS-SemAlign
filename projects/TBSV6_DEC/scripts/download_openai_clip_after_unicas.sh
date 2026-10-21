#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
WAIT_SESSION="unicas_download_20260908"
OUTPUT_DIR="$PROJECT_ROOT/assets/foundation_models/openai_clip"
OUTPUT_FILE="$OUTPUT_DIR/ViT-B-32.pt"
EXPECTED_SHA256="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
URL="https://openaipublic.azureedge.net/clip/models/$EXPECTED_SHA256/ViT-B-32.pt"

cd "$PROJECT_ROOT"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  sleep 30
done

mkdir -p "$OUTPUT_DIR"
curl -L --fail --retry 5 --retry-delay 5 --continue-at - \
  "$URL" \
  --output "$OUTPUT_FILE"

observed_sha256="$(sha256sum "$OUTPUT_FILE" | awk '{print $1}')"
if [[ "$observed_sha256" != "$EXPECTED_SHA256" ]]; then
  echo "OpenAI CLIP checkpoint SHA-256 mismatch."
  exit 1
fi
sha256sum "$OUTPUT_FILE" > "$OUTPUT_FILE.sha256"
