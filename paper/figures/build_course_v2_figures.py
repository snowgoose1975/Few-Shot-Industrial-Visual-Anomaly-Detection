"""Draw the shot curves and render verified VisA cases from saved patch maps."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STATS = REPO/'reports/course_v2'
sys.path.insert(0, str(REPO/'AnomalyDINO'))
from src.utils import dists2map


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def shot_curves():
    summary = rows(STATS/'comparison_mean_sd.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85))
    fig.subplots_adjust(left=.10, right=.98, bottom=.24, top=.85, wspace=.35)
    specs = [('template','Template','#767676','s'), ('official','Official','#24638A','o'),
             ('improved','Improved','#087E70','D')]
    for ax, metric, title in zip(axes, ('I_AUROC','P_AUROC'), ('Image AUROC','Pixel AUROC')):
        for key, label, color, marker in specs:
            rr = sorted((r for r in summary if r['method']==key and r['category']=='macro'),
                        key=lambda r:int(r['shot']))
            ax.errorbar(range(4), [100*float(r[metric+'_mean']) for r in rr],
                        yerr=[100*float(r[metric+'_sd']) for r in rr], label=label, color=color,
                        marker=marker, markersize=4, linewidth=1.35, capsize=2.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Normal references', fontsize=10)
        ax.set_xticks(range(4), ['1','2','4','8'])
        ax.set_ylabel('AUROC (%)', fontsize=10)
        ax.tick_params(labelsize=10)
        ax.grid(axis='y', color='#e3e8ec', linewidth=.7)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=10)
    fig.savefig(HERE/'course_v2_shots.pdf')
    plt.close(fig)


def case_grid(raw, maps_root):
    split = rows(raw/'split_csv/1cls.csv')
    cases = rows(STATS/'difficult_cases.csv')
    assert len(cases)==5
    fig, axes = plt.subplots(3, 5, figsize=(7.0, 3.84))
    fig.subplots_adjust(left=.10, right=.997, top=.87, bottom=.088, wspace=.08, hspace=.04)
    labels = {'pipe_fryum':'Pipe fryum','chewinggum':'Chewing gum','candle':'Candle',
              'cashew':'Cashew','fryum':'Fryum'}
    prepared = []
    for case in cases:
        category = case['category']
        sample = Path(case['sample'])
        ground = 'normal' if sample.parts[0]=='good' else 'anomaly'
        (match,) = [r for r in split if r['object']==category and r['split']=='test'
                    and Path(r['image']).name==sample.name and r['label']==ground]
        with Image.open(raw/match['image']) as im:
            rgb = np.asarray(im.convert('RGB'))
        if match['mask']:
            with Image.open(raw/match['mask']) as im:
                mask = np.asarray(im.convert('L'))>0
        else:
            mask = np.zeros(rgb.shape[:2],dtype=bool)
        assert mask.shape==rgb.shape[:2]
        with np.load(maps_root/f'{category}.npz', allow_pickle=False) as archive:
            heat = dists2map(archive[f"{case['index']}_{case['resolution']}"], mask.shape)
        prepared.append((rgb, mask, heat))
    ceiling = max(float(heat.max()) for _, _, heat in prepared)
    for i, (case, (rgb, mask, heat)) in enumerate(zip(cases, prepared)):
        axes[0,i].imshow(rgb)
        axes[1,i].imshow(mask,cmap='gray',vmin=0,vmax=1)
        axes[2,i].imshow(heat,cmap='viridis',vmin=0,vmax=ceiling)
        axes[0,i].set_title(f"{labels[case['category']]}\n{case['outcome']} / {case['resolution']} px",
                            fontsize=10, pad=6)
        for ax in axes[:, i]:
            ax.set_axis_off()
        if mask.any():
            yy, xx = np.where(mask)
            from matplotlib.patches import Rectangle
            # Delimit the official positive region for visibility in print.
            margin = 24
            x1,y1=max(0,int(xx.min())-margin),max(0,int(yy.min())-margin)
            x2,y2=min(mask.shape[1],int(xx.max())+margin+1),min(mask.shape[0],int(yy.max())+margin+1)
            for j in (0, 1, 2):
                axes[j,i].add_patch(Rectangle((x1,y1), x2-x1,y2-y1, fill=False,
                                              edgecolor='#fbbf49', linewidth=.9))
        bounds = axes[2,i].get_position()
        score = float(case['score'])
        threshold = float(case['threshold'])
        fig.text((bounds.x0+bounds.x1)/2, .037, f"{score:.3f} / {threshold:.3f}",
                 ha='center', va='center', fontsize=10)
    for ax, label in zip(axes[:, 0], ['Input','GT mask','Heatmap']):
        bounds = ax.get_position()
        fig.text(.040,(bounds.y0+bounds.y1)/2,label,ha='center',va='center',
                 rotation=90,fontsize=10)
    fig.savefig(HERE/'course_v2_cases.pdf')
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--maps', type=Path, required=True)
    args = parser.parse_args()
    shot_curves()
    case_grid(args.raw, args.maps)
