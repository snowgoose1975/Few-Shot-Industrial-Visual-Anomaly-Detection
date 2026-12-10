#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: bash AnomalyDINO/tools/run_course_v2.sh {smoke|part2|part3|all} PREPARED_VISA OUTPUT" >&2
  exit 2
fi
stage=$1
data=$(realpath "$2")
mkdir -p "$3"
out=$(realpath "$3")
cd "$(dirname "${BASH_SOURCE[0]}")/.."
manifest=$(realpath ../configs/anomalydino/course_v2_references.json)
python_bin=${PYTHON_BIN:-python}
device=${DEVICE:-cuda:0}
threads=${THREADS:-4}
export OMP_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads"

case "$stage" in
  smoke)
    "$python_bin" -u tools/run_assignment_protocol.py --data-root "$data" --reference-manifest "$manifest" \
      --objects candle --shots 1 --seeds 0 --resolutions 448 --device "$device" --stage all --output "$out/smoke_official"
    "$python_bin" -u tools/run_adaptive_resolution.py --data-root "$data" --reference-manifest "$manifest" \
      --objects candle --shot 1 --seed 0 --device "$device" --threads "$threads" \
      --mode threshold_iter --full-frame --max-added-images 1 --rounds 3 --patches-per-image 256 \
      --stage all --pixel-variant routed --resume --output "$out/smoke_improved"
    ;;
  part2|part3|all)
    if [[ "$stage" != part3 ]]; then
      "$python_bin" -u tools/run_assignment_protocol.py --data-root "$data" --reference-manifest "$manifest" \
        --shots 1 2 4 8 --seeds 0 1 2 --resolutions 448 --device "$device" --stage all --output "$out/official"
    fi
    if [[ "$stage" != part2 ]]; then
      for shot in 1 2 4 8; do
        for seed in 0 1 2; do
          "$python_bin" -u tools/run_adaptive_resolution.py --data-root "$data" --reference-manifest "$manifest" \
            --shot "$shot" --seed "$seed" --device "$device" --threads "$threads" \
            --mode threshold_iter --full-frame --max-added-images 1 --rounds 3 --patches-per-image 256 \
            --stage all --pixel-variant routed --resume --output "$out/improved/${shot}shot_seed${seed}"
        done
      done
    fi
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
