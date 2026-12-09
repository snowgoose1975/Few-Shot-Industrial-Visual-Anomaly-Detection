"""Aggregate complete threshold_iter VisA runs across the three matched seeds."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
VARIANTS = ('448', 'routed')
METRICS = ('I_AUROC', 'I_AP', 'I_F1_fixed', 'I_FPR_fixed', 'I_recall_fixed', 'P_AUROC',
           'P_AP', 'AUPRO_0_3', 'alarm_rate', 'call_rate896', 'admitted', 'inference_ms_per_image',
           'inference_with_maps_ms_per_image', 'bank_and_inference_with_maps_ms_per_image')


def read_summary(root, shot, seed, variant):
    path = root/f'{shot}shot_seed{seed}'/f'summary_{variant}.csv'
    if not path.is_file():
        raise SystemExit(f'Missing full evaluation: {path}')
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1:
        raise ValueError(f'Expected one summary row: {path}')
    row = rows[0]
    expected = dict(mode='threshold_iter', shot=str(shot), seed=str(seed),
                    pixel_variant=variant, classes='6', images='960')
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Unexpected run configuration or test size: {path}')
    return row


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    runs, summary = [], []
    for shot in SHOTS:
        by_variant = {variant: [] for variant in VARIANTS}
        for seed in SEEDS:
            for variant in VARIANTS:
                row = read_summary(root, shot, seed, variant)
                by_variant[variant].append(row)
                runs.append(row)
        for variant, rows in by_variant.items():
            entry = dict(shot=shot, variant=variant, seeds=len(rows))
            for metric in METRICS:
                values = [float(row[metric]) for row in rows]
                entry[f'{metric}_mean'] = mean(values)
                entry[f'{metric}_sd'] = stdev(values)
            summary.append(entry)
    write_csv(root/'all_seed_summaries.csv', runs)
    write_csv(root/'summary_by_shot.csv', summary)
    print(f'Saved {len(runs)} seed/variant summaries and {len(summary)} shot/variant aggregates in {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Parent directory of the 12 shot/seed runs.')
    summarize(parser.parse_args().output)
