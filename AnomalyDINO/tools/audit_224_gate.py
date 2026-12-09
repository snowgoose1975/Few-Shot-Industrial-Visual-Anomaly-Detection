"""Audit the observed 224 admission gate from saved predictions; no GPU or test-time labels."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def verify_status(row, gate):
    value = row['score_224']
    admitted = row['route'] == 'admitted'
    recorded = row.get('passed224')
    if recorded is not None and recorded != admitted:
        raise ValueError(f'224 pass/admission mismatch: {row["sample"]}')
    if admitted:
        if gate is None or not math.isfinite(value) or value > gate or row.get('mask_fallback_224'):
            raise ValueError(f'Invalid admitted 224 score: {row["sample"]}')
        return 'admitted'
    if row.get('mask_fallback_224'):
        return 'invalid_foreground'
    if not math.isfinite(value):
        return 'nonfinite_score'
    if gate is not None and value > gate:
        return 'above_threshold'
    return 'invalid_foreground' if recorded is None else 'unexplained_rejection'


def audit_run(run):
    config = json.loads((run/'run.json').read_text())
    if config['mode'] not in ('threshold_iter', 'adaptive'):
        raise ValueError(f'Unsupported run: {run}')
    for cls in config['objects']:
        result = json.loads((run/f'{cls}.json').read_text())
        rows = result['rows']
        gates = result['gates']
        audited = []
        for row in rows:
            if row['score_224'] is None:
                continue
            initial = row['score_initial_448'] <= gates['448']
            value448 = row.get('score_448_at_verify224')
            if row['mask_fallback_448'] or (value448 is not None and not value448 <= gates['448']):
                raise ValueError(f'224 checked a candidate that did not pass 448: {run}/{row["sample"]}')
            status = verify_status(row, gates['224'])
            if status == 'unexplained_rejection':
                raise ValueError(f'Unexplained 224 rejection: {run}/{row["sample"]}')
            audited.append(dict(
                shot=config['shot'], seed=config['seed'], object=cls, sample=row['sample'],
                label=int(Path(row['sample']).parts[0] != 'good'), round=row.get('verify224_round'),
                passed_initial448=int(initial), score_initial_448=row['score_initial_448'],
                score_448_at_verify224=value448, threshold448=gates['448'], score224=row['score_224'],
                threshold224=gates['224'], mask_fallback_224=row.get('mask_fallback_224'),
                status224=status, admitted=int(status == 'admitted'),
                alarm_final=row.get('alarm')))
        expected = sum(entry['verified224'] for entry in result.get('rounds', []))
        if config['mode'] == 'threshold_iter' and len(audited) != expected:
            raise ValueError(f'224 verification count mismatch: {run}/{cls}')
        if sum(row['admitted'] for row in audited) != sum(row['route'] == 'admitted' for row in rows):
            raise ValueError(f'224 admission count mismatch: {run}/{cls}')
        normal_total = sum(Path(row['sample']).parts[0] == 'good' for row in rows)
        yield config, cls, audited, len(rows), len(rows)-normal_total


def counts(rows):
    groups = Counter((row['label'], row['status224']) for row in rows)
    admitted_bad = groups[1, 'admitted']
    admitted_good = groups[0, 'admitted']
    rejected_bad = sum(value for (label, status), value in groups.items() if label and status != 'admitted')
    rejected_good = len(rows)-admitted_bad-admitted_good-rejected_bad
    return dict(checked=len(rows), checked_anomaly=admitted_bad+rejected_bad,
                blocked_anomaly=rejected_bad, admitted_anomaly=admitted_bad,
                blocked_normal=rejected_good, admitted_normal=admitted_good,
                blocked_anomaly_above_threshold=groups[1, 'above_threshold'],
                blocked_anomaly_invalid_foreground=groups[1, 'invalid_foreground'],
                blocked_anomaly_nonfinite=groups[1, 'nonfinite_score'],
                blocked_anomaly_initial448=sum(row['label'] and not row['admitted'] and
                                               row['passed_initial448'] for row in rows),
                blocked_anomaly_newly_eligible=sum(row['label'] and not row['admitted'] and
                                                  not row['passed_initial448'] for row in rows),
                anomaly_block_rate=rejected_bad/(admitted_bad+rejected_bad) if admitted_bad+rejected_bad else None)


def write_rows(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def audit(output, sources):
    candidates, detailed, summaries, per_shot, per_round = [], [], [], [], []
    for source, root in sources:
        runs = [root] if (root/'run.json').is_file() else sorted(root.glob('*shot_seed*'))
        if not runs:
            raise ValueError(f'No prediction runs: {root}')
        source_rows, shot_rows, round_rows = [], defaultdict(list), defaultdict(list)
        total = anomalies = 0
        caps = set()
        for run in runs:
            for config, cls, rows, images, bad in audit_run(run):
                total += images
                anomalies += bad
                caps.add(config['max_added_images'])
                detailed.append(dict(source=source, cap=config['max_added_images'], shot=config['shot'],
                                     seed=config['seed'], object=cls, images=images, anomalies=bad,
                                     **counts(rows)))
                for row in rows:
                    candidates.append(dict(source=source, **row))
                    if row['round'] is not None:
                        round_rows[config['shot'], row['round']].append(row)
                source_rows.extend(rows)
                shot_rows[config['shot']].extend(rows)
        if len(caps) != 1:
            raise ValueError(f'Mixed capacities within {source}: {caps}')
        cap = caps.pop()
        summaries.append(dict(source=source, cap=cap, images=total, anomalies=anomalies, **counts(source_rows)))
        per_shot.extend(dict(source=source, cap=cap, shot=shot, **counts(rows))
                        for shot, rows in sorted(shot_rows.items()))
        per_round.extend(dict(source=source, cap=cap, shot=shot, round=number, **counts(rows))
                         for (shot, number), rows in sorted(round_rows.items()))
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output/'gate224_overall.csv', summaries)
    write_rows(output/'gate224_by_shot.csv', per_shot)
    write_rows(output/'gate224_by_class_seed.csv', detailed)
    if per_round:
        write_rows(output/'gate224_by_round.csv', per_round)
    fields = ('source', 'shot', 'seed', 'object', 'sample', 'label', 'round', 'passed_initial448',
              'score_initial_448', 'score_448_at_verify224', 'threshold448', 'score224', 'threshold224',
              'mask_fallback_224', 'status224', 'admitted', 'alarm_final')
    write_rows(output/'gate224_candidates.csv', candidates, fields)
    for row in summaries:
        print(f"{row['source']}: blocked anomaly {row['blocked_anomaly']}/{row['checked_anomaly']}; "
              f"admitted anomaly={row['admitted_anomaly']}; blocked normal={row['blocked_normal']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', required=True, nargs=2, action='append', metavar=('NAME', 'DIR'))
    args = parser.parse_args()
    audit(args.output, [(name, Path(path)) for name, path in args.source])
