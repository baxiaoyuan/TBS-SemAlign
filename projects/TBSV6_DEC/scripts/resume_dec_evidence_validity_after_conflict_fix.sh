#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/hy-tmp/TBS/TBSV6_DEC"
OUTPUT_ROOT="$PROJECT_ROOT/results/dec_evidence_validity_20260908"
MANIFEST="$PROJECT_ROOT/configs/dec_evidence_validity_suite.yaml"
THRESHOLD_REGISTRY="$OUTPUT_ROOT/threshold_registry.json"
OLD_INPUT_AUDIT="$OUTPUT_ROOT/training_input_sha256.txt"
AMENDMENT_AUDIT="$OUTPUT_ROOT/conflict_policy_v2_input_sha256.txt"

cd "$PROJECT_ROOT"

if [[ -n "${CUBLAS_WORKSPACE_CONFIG:-}" ]] \
  && [[ "$CUBLAS_WORKSPACE_CONFIG" != ":4096:8" ]]; then
  echo "Conflicting CUBLAS_WORKSPACE_CONFIG; DEC continuation is blocked."
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

if [[ ! -s "$OLD_INPUT_AUDIT" ]]; then
  echo "Original training-input audit is missing: $OLD_INPUT_AUDIT"
  exit 1
fi
if [[ -e "$THRESHOLD_REGISTRY" ]]; then
  echo "Threshold registry already exists; refusing to replace: $THRESHOLD_REGISTRY"
  exit 1
fi
if [[ -e "$OUTPUT_ROOT/summary" ]]; then
  echo "Summary directory already exists; refusing to mix outputs."
  exit 1
fi

# The suite manifest and summarizer are the only amended inputs. All files that
# affected model training must remain byte-identical to the original audit.
while read -r expected path; do
  case "$path" in
    "$MANIFEST"|scripts/summarize_dec_evidence_validity.py)
      continue
      ;;
  esac
  if [[ ! -f "$path" ]]; then
    echo "Previously frozen training input is missing: $path"
    exit 1
  fi
  observed="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$observed" != "$expected" ]]; then
    echo "Previously frozen training input changed: $path"
    exit 1
  fi
done < "$OLD_INPUT_AUDIT"

variants=(
  without_dec
  support_only
  without_sufficiency
  without_contradiction
  full_dec
)
seeds=(260830 260831 260832)

for variant in "${variants[@]}"; do
  for seed in "${seeds[@]}"; do
    run_root="$OUTPUT_ROOT/runs/$variant/seed_$seed"
    for required in \
      "$run_root/resolved_config.yaml" \
      "$run_root/checkpoint/SUCCESS.json" \
      "$run_root/checkpoint/best.pt" \
      "$run_root/val_dec_predictions.jsonl" \
      "$run_root/validation_metrics.json"; do
      if [[ ! -s "$required" ]]; then
        echo "Completed validation artifact is missing: $required"
        exit 1
      fi
    done
    if [[ -e "$run_root/test_dec_predictions.jsonl" ]]; then
      echo "Test prediction exists before v2 threshold freeze: $run_root"
      exit 1
    fi
  done
done

python -m pytest -q \
  tests/test_dec_evidence_validity_summary.py \
  tests/test_dec.py \
  tests/test_positive_mil_grouping.py

sha256sum \
  "$MANIFEST" \
  scripts/summarize_dec_evidence_validity.py \
  tests/test_dec_evidence_validity_summary.py \
  docs/DEC_EVIDENCE_VALIDITY_PROTOCOL.md \
  > "$AMENDMENT_AUDIT"

# This step reads validation predictions only. The whole conflicting group is
# excluded under the registered v2 rule before selecting Full-DEC thresholds.
python scripts/summarize_dec_evidence_validity.py \
  --stage freeze-thresholds \
  --manifest "$MANIFEST" \
  --threshold-registry "$THRESHOLD_REGISTRY"
test -s "$THRESHOLD_REGISTRY"

for variant in "${variants[@]}"; do
  for seed in "${seeds[@]}"; do
    run_root="$OUTPUT_ROOT/runs/$variant/seed_$seed"
    python -u scripts/export_dec_predictions.py \
      --config "$run_root/resolved_config.yaml" \
      --checkpoint "$run_root/checkpoint/best.pt" \
      --split test \
      --tta 1 \
      --output "$run_root/test_dec_predictions.jsonl"
    test -s "$run_root/test_dec_predictions.jsonl"
  done
done

sha256sum -c "$AMENDMENT_AUDIT"

python scripts/summarize_dec_evidence_validity.py \
  --stage summarize \
  --manifest "$MANIFEST" \
  --threshold-registry "$THRESHOLD_REGISTRY" \
  --output-dir "$OUTPUT_ROOT/summary"

test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.json"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.csv"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_summary.md"
test -s "$OUTPUT_ROOT/summary/dec_evidence_validity_group_results.jsonl"

