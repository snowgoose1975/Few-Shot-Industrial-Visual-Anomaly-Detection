"""Collect seed/class AUROC and render five observed errors from the frozen run."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import dists2map

CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, part1):
    rows = []
    official = root/'official'
    timings = {(r['class'],r['shot'],r['seed']):r for r in read_csv(official/'efficiency.csv')}
    for row in read_csv(official/'all_metrics.csv'):
        key = row['class_name'],row['shot'],row['seed']
        perf = timings[key]
        dt = sum(float(perf[f]) for f in
                 ('read_preprocess_mean_s','feature_extraction_mean_s','scoring_mean_s'))
        rows.append(dict(method='official',category=key[0],shot=int(key[1]),seed=int(key[2]),
                         I_AUROC=float(row['I_AUROC']),P_AUROC=float(row['P_AUROC']),
                         inference_ms=1000*dt,peak_gpu_bytes=int(perf['peak_gpu_allocated_bytes'])))
    for shot in (1,2,4,8):
        for seed in range(3):
            source = root/f'improved/{shot}shot_seed{seed}/metrics_per_class_routed.csv'
            for row in read_csv(source):
                rows.append(dict(method='improved',category=row['object'],shot=shot,seed=seed,
                                 I_AUROC=float(row['I_AUROC']),P_AUROC=float(row['P_AUROC']),
                                 inference_ms=float(row['inference_ms_per_image']),
                                 peak_gpu_bytes=int(row['peak_cuda_allocated_bytes'])))
    if part1:
        for row in read_csv(part1):
            rows.append(dict(method='template',category=row['class'],shot=int(row['shot']),seed=int(row['seed']),
                             I_AUROC=float(row['I_AUROC']),P_AUROC=float(row['P_AUROC']),
                             inference_ms='',peak_gpu_bytes=0))
    result = []
    for method in sorted({r['method'] for r in rows}):
        for shot in (1,2,4,8):
            seed_rows = [[r for r in rows if r['method']==method and r['shot']==shot and r['seed']==seed]
                         for seed in range(3)]
            if any(len(group)!=6 or {r['category'] for r in group}!=set(CLASSES) for group in seed_rows):
                raise ValueError(f'Incomplete comparison: {method}/{shot}')
            for category in (*CLASSES,'macro'):
                metrics = dict(method=method,category=category,shot=shot)
                for key in ('I_AUROC','P_AUROC'):
                    values = [mean(r[key] for r in group if category=='macro' or category==r['category'])
                              for group in seed_rows]
                    metrics[key+'_mean'] = mean(values)
                    metrics[key+'_sd'] = stdev(values)
                result.append(metrics)
    write_csv(root/'comparison_per_class_seed.csv',rows)
    write_csv(root/'comparison_mean_sd.csv',result)


def cases(root, data):
    job = root/'improved/1shot_seed0'
    selected = []
    for cls in CLASSES:
        result = json.loads((job/f'{cls}.json').read_text(encoding='utf-8'))
        threshold = result['alarm_threshold_448']
        for i,row in enumerate(result['rows']):
            sample = row['sample']
            anomaly = Path(sample).parts[0]!='good'
            if row['alarm']==anomaly:
                continue
            selected.append(dict(category=cls,sample=sample,index=i,score=row['score_final'],
                                 threshold=threshold,outcome='FN' if anomaly else 'FP',
                                 resolution=row['pixel_scales'][0]))
    chosen = []
    for target in ('FN','FP','FN','FP','FN'):
        pool = [r for r in selected if r not in chosen]
        if not pool:
            break
        used = {r['category'] for r in chosen}
        item = max(pool,key=lambda r:(r['outcome']==target,r['category'] not in used,
                                        abs(r['score']-r['threshold'])))
        chosen.append(item)
    if not chosen:
        print('No observed image-level errors for this run.')
        return
    fig,axes = plt.subplots(len(chosen),3,figsize=(9,2.5*len(chosen)),squeeze=False,layout='constrained')
    for row,ax in zip(chosen,axes):
        cls,sample = row['category'],Path(row['sample'])
        with Image.open(data/cls/'test'/sample) as image:
            rgb = np.asarray(image.convert('RGB'))
        ground = np.zeros(rgb.shape[:2],dtype=bool)
        if row['outcome']=='FN':
            with Image.open(data/cls/'ground_truth'/sample.with_suffix('.png')) as mask:
                ground = np.asarray(mask)>0
        with np.load(job/f'{cls}.npz',allow_pickle=False) as maps:
            heat = dists2map(maps[f"{row['index']}_{row['resolution']}"],ground.shape)
        ax[0].imshow(rgb)
        ax[1].imshow(ground,cmap='gray',vmin=0,vmax=1)
        ax[2].imshow(heat,cmap='viridis')
        ax[0].set_title(f'{cls} / {sample.name}')
        ax[1].set_title('Official mask')
        ax[2].set_title(f"{row['outcome']} / {row['resolution']} px")
        for panel in ax:
            panel.set_axis_off()
    fig.savefig(root/'difficult_cases.pdf')
    plt.close(fig)
    write_csv(root/'difficult_cases.csv',chosen)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--part1',type=Path)
    args = parser.parse_args()
    summarize(args.output,args.part1)
    cases(args.output,args.data_root)
