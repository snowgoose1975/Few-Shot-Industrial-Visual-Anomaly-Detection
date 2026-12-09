#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash tools/run_threshold_suite.sh {predict|evaluate|summarize} OUTPUT [SEED ...]" >&2
  exit 2
fi

stage=$1
output=$2
shift 2
case "$stage" in
  predict|evaluate|summarize) ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
mkdir -p "$output"
output=$(cd "$output" && pwd -P)
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$stage" == summarize ]]; then
  python tools/summarize_threshold_suite.py "$output"
  exit
fi

if (( $# == 0 )); then set -- 0 1 2; fi
for seed in "$@"; do
  case "$seed" in
    0|1|2) ;;
    *) echo "Unknown seed: $seed" >&2; exit 2 ;;
  esac
done

data=${DATA_ROOT:-"$PWD/../data/visa_pytorch/1cls"}
manifest=${REFERENCE_MANIFEST:-"$PWD/../configs/anomalydino/reference_manifest.json"}
device=${DEVICE:-cuda:0}
threads=${THREADS:-4}
cap=${CAP_PER_ROUND:-2}

for seed in "$@"; do
  for shot in 1 2 4 8; do
    job="$output/${shot}shot_seed${seed}"
    echo "[$stage] ${shot}-shot seed ${seed}: ${job}"
    if [[ "$stage" == predict ]]; then
      python -u tools/run_adaptive_resolution.py --stage predict --mode threshold_iter --resume \
        --output "$job" --data-root "$data" --reference-manifest "$manifest" \
        --device "$device" --threads "$threads" --shot "$shot" --seed "$seed" \
        --rounds 3 --max-added-images "$cap" --patches-per-image 256
    else
      python -u tools/run_adaptive_resolution.py --stage evaluate --pixel-variant both \
        --output "$job" --threads "$threads"
    fi
  done
done
