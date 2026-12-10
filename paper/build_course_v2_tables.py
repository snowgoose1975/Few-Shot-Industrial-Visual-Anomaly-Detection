"""Build the manuscript tables from the audited six-category CSV files."""
import csv
from pathlib import Path


PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / 'reports/course_v2'
TABLES = PAPER / 'tables'
SHOTS = (1, 2, 4, 8)
CLASSES = dict(candle='Candle', capsules='Capsules', cashew='Cashew',
               chewinggum='Chewing gum', fryum='Fryum', pipe_fryum='Pipe fryum')
METHODS = ('template', 'official', 'improved')
METRICS = ('I_AUROC', 'P_AUROC')


def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(name, rows):
    (TABLES / f'{name}.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def bold_best(values, direction=max, places=2):
    rounded = [round(x, places) for x in values]
    best = direction(rounded)
    return [rf'\textbf{{{x:.{places}f}}}' if x == best else f'{x:.{places}f}' for x in rounded]


def row(cells):
    return ' & '.join(cells) + r'\\'


def main():
    TABLES.mkdir(exist_ok=True)
    summary = {(r['method'], r['category'], int(r['shot'])): r for r in read('comparison_mean_sd.csv')}
    for name, categories in [('macro', ['macro']), ('categories', CLASSES)]:
        rows = []
        for shot in SHOTS:
            if rows and name == 'categories':
                rows.append(r'\midrule')
            for category in categories:
                entries = [summary[(m, category, shot)] for m in METHODS]
                cells = [str(shot)] + ([CLASSES[category]] if name == 'categories' else [])
                for metric in METRICS:
                    means = bold_best([100 * float(r[f'{metric}_mean']) for r in entries])
                    for r, value in zip(entries, means):
                        if name == 'macro':
                            value += r'$\pm$' + f"{100 * float(r[f'{metric}_sd']):.2f}"
                        cells.append(value)
                rows.append(row(cells))
        table(name, rows + [r'\bottomrule'])

    rows = []
    for r, a in zip(read('score_ablation.csv'), read('admission_by_shot.csv')):
        assert r['shot'] == a['shot']
        cells = [r['shot']]
        for metric, direction in [('auc', max), ('fpr', min), ('recall', max)]:
            cells.extend(bold_best([100 * float(r[f'{stage}_{metric}']) for stage in ('initial', 'final')], direction))
        cells.append(f"{100 * int(a['routed']) / int(a['images']):.2f}")
        rows.append(row(cells))
    table('ablation', rows + [r'\bottomrule'])

    timings = {(r['method'], int(r['shot'])): r for r in read('efficiency_by_shot.csv')}
    rows = []
    for shot in SHOTS:
        rows.append(row([str(shot), *[
            cell for metric in ('inference_ms_per_image', 'peak_gpu_mib')
            for cell in bold_best([float(timings[(m, shot)][metric]) for m in METHODS[1:]], min, 1)
        ]]))
    table('efficiency', rows + [r'\bottomrule'])

    rows = [r'\begin{tabular}{llrrcc}', r'\toprule',
            row(['Category', 'Sample', '448 score', 'Threshold', 'Outcome', 'Map (px)']), r'\midrule']
    for r in read('difficult_cases.csv'):
        rows.append(row([CLASSES[r['category']], r['sample'], f"{float(r['score']):.3f}",
                         f"{float(r['threshold']):.3f}", r['outcome'], r['resolution']]))
    table('difficult_cases', rows + [r'\bottomrule', r'\end{tabular}'])


if __name__ == '__main__':
    main()
