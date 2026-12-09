#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
  echo "Usage: bash tools/run_capacity_sweep.sh OUTPUT" >&2
  exit 2
fi
mkdir -p "$1"
output=$(cd "$1" && pwd -P)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec 9>"$output/.sweep.lock"
flock -n 9 || { echo "Sweep already running: $output" >&2; exit 1; }

for cap in 0 1 2 4 8; do
  CAP_PER_ROUND="$cap" bash tools/run_threshold_suite.sh predict "$output/cap$cap"
done

python tools/audit_224_gate.py --output "$output" \
  --source cap0 "$output/cap0" --source cap1 "$output/cap1" --source cap2 "$output/cap2" \
  --source cap4 "$output/cap4" --source cap8 "$output/cap8"

for cap in 0 1 2 4 8; do
  bash tools/run_threshold_suite.sh evaluate "$output/cap$cap"
  bash tools/run_threshold_suite.sh summarize "$output/cap$cap"
done

python - "$output" <<'PY'
import csv
from pathlib import Path
import sys

output = Path(sys.argv[1])
rows = []
for cap in (0, 1, 2, 4, 8):
    folder = output / f'cap{cap}'
    with (folder/'summary_by_shot.csv').open(encoding='utf-8-sig', newline='') as stream:
        summaries = list(csv.DictReader(stream))
    assert {(row['shot'], row['variant'], row['seeds']) for row in summaries} == {
        (shot, variant, '3') for shot in ('1', '2', '4', '8') for variant in ('448', 'routed')}
    rows.extend(dict(cap_per_round=cap, **row) for row in summaries)
with (output/'capacity_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Saved {len(rows)} capacity comparisons to {output}/capacity_comparison.csv')
PY
