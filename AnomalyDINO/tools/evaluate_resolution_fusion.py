"""Offline, fixed-rule fusion of saved 224/448/896 predictions. No backbone/TIFF."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter, label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.post_eval import _ranked_pixel_metrics
from src.utils import dists2map

RESOLUTIONS = (224, 448, 896)
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
PIXEL_METHODS = ('single_224', 'single_448', 'single_896', 'pixel_mean_3', 'pixel_median_3')
IMAGE_METHODS = ('single_224', 'single_448', 'single_896', 'image_mean_3', 'image_mean_224_896')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resized_shape(height, width, resolution):
    """Match torchvision Resize(int) with no max_size."""
    if height <= width:
        return resolution, int(resolution*width/height)
    return int(resolution*height/width), resolution


def restore(patch, shape, resolution, geometry):
    height, width = shape
    rh, rw = resized_shape(height, width, resolution)
    if patch.shape != (rh//14, rw//14):
        raise ValueError(f'Grid {patch.shape} inconsistent with input {shape}, resolution {resolution}')
    if geometry == 'legacy':
        return dists2map(patch, shape)
    # Full-image output pixel centers -> original resized input -> patch centers.
    # Nearest extension only supplies boundary interpolation; evaluation subsequently
    # excludes the right/bottom areas that any scale did not observe.
    sy, sx = rh/(height*14), rw/(width*14)
    mapped = affine_transform(patch, np.diag([sy, sx]),
                              offset=[sy*.5-.5, sx*.5-.5], output_shape=shape,
                              order=1, mode='nearest', prefilter=False)
    return gaussian_filter(mapped, sigma=4)


def fuse_pixel(maps, method):
    if method.startswith('single_'):
        return maps[int(method.split('_')[1])]
    if method == 'pixel_mean_3':
        return (maps[224]+maps[448]+maps[896])/3
    if method == 'pixel_median_3':
        return np.median(np.stack([maps[r] for r in RESOLUTIONS]), axis=0)
    raise ValueError(method)


def classify(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r>0)
    index = int(np.argmax(f[:-1]))
    return {'I_AUROC': float(roc_auc_score(y, scores)),
            'I_AP': float(average_precision_score(y, scores)),
            'I_F1_test_max': float(f[index]), 'test_max_F1_threshold': float(thresholds[index])}


def preflight(data, folders, classes, geometry, smoke):
    import yaml
    signature = hashlib.sha256()
    for source in [Path(__file__), ROOT/'src/post_eval.py', ROOT/'src/utils.py']:
        signature.update(source.read_bytes())
    configs = {r: yaml.safe_load((folder/'args.yaml').read_text()) for r, folder in folders.items()}
    prep = [yaml.safe_load((folder/'preprocess.yaml').read_text()) for folder in folders.values()]
    if not all(p == prep[0] for p in prep):
        raise ValueError('Preprocessing settings differ across scales')
    for res, cfg in configs.items():
        if cfg['resolution'] != res or 1 not in cfg['shots'] or cfg['model_name'] != 'dinov2_vits14':
            raise ValueError(f'Unsupported input configuration at {res}')
        for key in ['preprocess', 'knn_metric', 'k_neighbors', 'mask_ref_images', 'model_name']:
            if cfg[key] != configs[448][key]:
                raise ValueError(f'Mismatched configuration: {key}')
    records, geometry_rows = {}, []
    counts = {'images': 0, 'full_pixels': 0, 'evaluated_pixels': 0, 'excluded_GT_pixels': 0}
    for cls in classes:
        records[cls] = []
        files = sorted((data/cls/'test').glob('*/*.JPG'))
        if smoke:
            names = {'bad/000.JPG', 'bad/001.JPG', 'bad/002.JPG', 'bad/067.JPG',
                     'good/006.JPG', 'good/012.JPG', 'good/013.JPG', 'good/367.JPG'}
            files = [p for p in files if p.relative_to(data/cls/'test').as_posix() in names]
        if not files:
            raise ValueError(f'Empty test set for {cls}')
        for image_path in files:
            name = image_path.relative_to(data/cls/'test')
            with Image.open(image_path) as image:
                shape = (image.height, image.width)
            valid_h, valid_w = shape
            preds = {}
            for res, folder in folders.items():
                pred = folder/'anomaly_maps/seed=0'/cls/'test'/name.with_suffix('.npy')
                patch = np.load(pred, allow_pickle=False)
                rh, rw = resized_shape(*shape, res)
                if patch.shape != (rh//14, rw//14) or not np.isfinite(patch).all():
                    raise ValueError(f'Invalid grid/values: {pred}')
                if geometry == 'crop_aligned':
                    valid_h = min(valid_h, (patch.shape[0]*14*shape[0])//rh)
                    valid_w = min(valid_w, (patch.shape[1]*14*shape[1])//rw)
                preds[res] = pred
                stat = pred.stat()
                signature.update(f'{pred}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
                geometry_rows.append({'class': cls, 'sample': name.as_posix(), 'resolution': res,
                                      'original_h': shape[0], 'original_w': shape[1],
                                      'resized_h': rh, 'resized_w': rw,
                                      'retained_h': patch.shape[0]*14, 'retained_w': patch.shape[1]*14})
            gt_path = None if name.parts[0] == 'good' else data/cls/'ground_truth'/name.with_suffix('.png')
            label_value = int(gt_path is not None)
            if gt_path is not None:
                gt = np.asarray(Image.open(gt_path)) > 0
                if gt.shape != shape or not gt.any():
                    raise ValueError(f'Invalid anomaly label: {gt_path}')
                counts['excluded_GT_pixels'] += int(gt.sum()-gt[:valid_h, :valid_w].sum())
                stat = gt_path.stat()
                signature.update(f'{gt_path}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
            stat = image_path.stat()
            signature.update(f'{image_path}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
            records[cls].append({'sample': name.as_posix(), 'image': image_path, 'shape': shape,
                                 'valid': (valid_h, valid_w), 'gt': gt_path,
                                 'label': label_value, 'preds': preds})
            counts['images'] += 1
            counts['full_pixels'] += shape[0]*shape[1]
            counts['evaluated_pixels'] += valid_h*valid_w
    signature.update(json.dumps([classes, geometry, smoke]).encode())
    return records, geometry_rows, counts, signature.hexdigest()


def image_evaluation(records, metrics, smoke):
    results, rows = [], []
    for cls, items in records.items():
        y = np.array([item['label'] for item in items])
        scores = {}
        for res in RESOLUTIONS:
            values = []
            for item in items:
                patch = np.load(item['preds'][res])
                ordered = np.sort(patch.ravel())[::-1]
                values.append(float(ordered[:max(1, int(len(ordered)*.01))].mean()))
            scores[f'single_{res}'] = np.array(values)
        scores['image_mean_3'] = sum(scores[f'single_{r}'] for r in RESOLUTIONS)/3
        scores['image_mean_224_896'] = (scores['single_224']+scores['single_896'])/2
        for method in IMAGE_METHODS:
            result = {'class': cls, 'method': method, **classify(y, scores[method])}
            if not smoke and method.startswith('single_'):
                old = metrics[int(method.split('_')[1])][cls]
                np.testing.assert_allclose([result['I_AUROC'],result['I_AP'],result['I_F1_test_max']],
                                           [old['classification_AUROC'],old['classification_AP'],old['classification_F1']], atol=1e-10)
            results.append(result)
        for i, item in enumerate(items):
            rows.append({'class': cls, 'sample': item['sample'], 'label': item['label'],
                         **{method: float(scores[method][i]) for method in IMAGE_METHODS}})
    return results, rows


def pixel_evaluation(items, method, geometry, chunk_size):
    total = sum(item['valid'][0]*item['valid'][1] for item in items)
    weights = np.zeros(total, dtype=np.float64)
    scores = np.empty(total, dtype=np.float64)
    offset = regions = 0
    for number, item in enumerate(items, 1):
        h, w = item['valid']
        if method.startswith('single_'):
            needed = [int(method.split('_')[1])]
        else:
            needed = RESOLUTIONS
        maps = {r: restore(np.load(item['preds'][r]), item['shape'], r, geometry) for r in needed}
        prediction = fuse_pixel(maps, method)[:h, :w]
        stop = offset+prediction.size
        scores[offset:stop] = prediction.ravel()
        if item['gt'] is not None:
            gt = (np.asarray(Image.open(item['gt'])) > 0)[:h, :w]
            components, count = label(gt, np.ones((3, 3), dtype=int))
            sizes = np.bincount(components.ravel())
            lookup = np.zeros(len(sizes)); lookup[1:] = 1.0/sizes[1:]
            weights[offset:stop] = lookup[components.ravel()]
            regions += count
        offset = stop
        del maps, prediction
        if number % 25 == 0 or number == len(items):
            print(f'  reconstruct {number}/{len(items)}', flush=True)
    print(f'  exact ranking of {total:,} pixels (one sort)', flush=True)
    pro, auc, f1, ap = _ranked_pixel_metrics(scores, weights, regions, chunk_size=chunk_size, include_ap=True)
    return {'P_AUROC': auc, 'AUPRO_0.3': pro, 'P_F1_test_max': f1, 'P_AP': ap}


def summaries(rows, metrics):
    methods = list(dict.fromkeys(r['method'] for r in rows))
    result = []
    for method in methods:
        subset = [r for r in rows if r['method'] == method]
        result.append({'method': method, 'classes': len(subset),
                       **{key: float(np.mean([r[key] for r in subset])) for key in metrics}})
    return result


def draw_cases(out, records, geometry):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = {('candle', 'good/0400.JPG'), ('cashew', 'bad/053.JPG'),
                ('cashew', 'bad/045.JPG'), ('cashew', 'bad/067.JPG'),
                ('cashew', 'good/367.JPG'), ('capsules', 'bad/036.JPG'),
                ('chewinggum', 'bad/073.JPG'), ('pipe_fryum', 'bad/052.JPG')}
    dest = out/'cases'; dest.mkdir(exist_ok=True)
    for cls, items in records.items():
        for item in items:
            if (cls, item['sample']) not in selected:
                continue
            image = Image.open(item['image']).convert('RGB')
            display = image.copy(); display.thumbnail((300, 300))
            gt = np.zeros(item['shape'], dtype=bool) if item['gt'] is None else np.asarray(Image.open(item['gt']))>0
            mask = np.asarray(Image.fromarray(gt.astype('uint8')).resize(display.size, Image.Resampling.NEAREST))>0
            maps = {r: restore(np.load(item['preds'][r]), item['shape'], r, geometry) for r in RESOLUTIONS}
            shown = {method: fuse_pixel(maps, method) for method in PIXEL_METHODS}
            h,w = item['valid']
            vmax = max(float(m[:h,:w].max()) for m in shown.values())
            fig,axes = plt.subplots(1,7,figsize=(18,3.5))
            axes[0].imshow(display); axes[0].set_title('Original | '+('bad' if item['label'] else 'good'))
            axes[1].imshow(display)
            overlay = np.zeros((*mask.shape,4)); overlay[mask]=[1,0,0,.75]
            axes[1].imshow(overlay); axes[1].set_title('Ground truth')
            for ax,method in zip(axes[2:], PIXEL_METHODS):
                m = shown[method].copy()
                m[h:,:] = np.nan; m[:,w:] = np.nan
                small = cv2.resize(m, display.size, interpolation=cv2.INTER_AREA)
                ax.imshow(display)
                heat = ax.imshow(np.ma.masked_invalid(small),cmap='turbo',vmin=0,vmax=vmax,alpha=.55)
                ax.set_title(method.replace('single_','').replace('pixel_',''),fontsize=9)
            for ax in axes: ax.axis('off')
            fig.suptitle(f'{cls}/{item["sample"]} | {geometry} | continuous maps, NOT binary decisions')
            fig.subplots_adjust(top=.8,bottom=.05,right=.96,wspace=.07)
            cax=fig.add_axes([.971,.16,.008,.48]);fig.colorbar(heat,cax=cax)
            fig.savefig(dest/f'{cls}_{item["sample"].replace("/","_").replace(".JPG", ".jpg")}',dpi=110,bbox_inches='tight')
            plt.close(fig)


def report(out, image_rows, pixel_rows, manifest):
    import html
    tables = []
    for title, rows, columns in [
        ('Image-level classification', image_rows, ['I_AUROC', 'I_AP', 'I_F1_test_max']),
        ('Pixel-level localization', pixel_rows, ['P_AUROC', 'AUPRO_0.3', 'P_F1_test_max', 'P_AP'])]:
        summary = summaries(rows, columns)
        table(out/('image_summary.csv' if title.startswith('Image') else 'pixel_summary.csv'), summary)
        block = '<h2>'+title+' (%, class macro average)</h2><table><tr><th>Method</th>'+''.join('<th>'+c+'</th>' for c in columns)+'</tr>'
        for row in summary:
            block += '<tr><td>'+row['method']+'</td>'+''.join(f'<td>{100*row[c]:.2f}</td>' for c in columns)+'</tr>'
        tables.append(block+'</table>')
        for row in summary:
            print(title, row['method'], ' '.join(f'{c}={row[c]*100:.2f}' for c in columns), flush=True)
    text = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定规则多尺度融合</title><style>body{max-width:1100px;margin:35px auto;padding:15px;font:16px/1.7 system-ui}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccc}aside{padding:15px;background:#fff0c9}</style><h1>Fixed-rule resolution fusion</h1>'
    text += '<aside>1-shot, seed 0. No learned routing or tuned weights. Image and pixel fusion are separate outputs; a row in one table does not define a row in the other. F1 is test-optimized, not a deployment threshold. All CSV metrics use fractions [0,1]; displayed tables use percentages. Raw distances are fused without per-image normalization or test-normal calibration.</aside>'
    text += '<p>Geometry: '+html.escape(manifest['geometry'])+'. Pixel baselines and fusions are all evaluated anew under the same geometry. See geometry.csv and manifest.json for common coverage and excluded GT pixels. These pixel scores need not equal the older full-frame legacy results.</p>'
    text += ''.join(tables)
    text += '<p><a href="image_metrics_per_class.csv">Image metrics per class</a> · <a href="pixel_metrics_per_class.csv">Pixel metrics per class</a> · <a href="image_scores.csv">Per-image scores</a> · <a href="manifest.json">Manifest</a></p></html>'
    text = text.replace('</html>', '<h2>Preset diagnostic cases</h2><p>Original / GT / 224 / 448 / 896 / pixel mean / pixel median. Shared color scale within each figure only. Unevaluated right/bottom strips have no heatmap overlay. These are continuous scores, not thresholded predictions.</p>' + ''.join(
        f'<p>{html.escape(p.name)}</p><a href="cases/{p.name}"><img loading="lazy" style="max-width:100%" src="cases/{p.name}"></a>'
        for p in sorted((out/'cases').glob('*.jpg'))) + '</html>')
    (out/'report.html').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--objects', nargs='+', choices=CLASSES, default=list(CLASSES))
    parser.add_argument('--geometry', choices=['crop_aligned', 'legacy'], default='crop_aligned')
    parser.add_argument('--smoke', action='store_true', help='Only eight fixed cashew images.')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--chunk-size', type=int, default=500_000)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error('--chunk-size must be positive')
    classes = ['cashew'] if args.smoke else list(dict.fromkeys(args.objects))
    folders = {r: ROOT/'results_VisA'/f'dinov2_vits14_{r}'/('1-shot_preprocess=agnostic' if r == 448 else '1-shot_preprocess=agnostic_sixclasses_resolution_check') for r in RESOLUTIONS}
    records, geometry_rows, counts, fingerprint = preflight(args.data_root.resolve(), folders, classes, args.geometry, args.smoke)
    out = args.output or ROOT/'results_comparison'/f'fusion_224_448_896_1shot_seed0_{args.geometry}{"_smoke" if args.smoke else ""}'
    out = out.resolve(); out.mkdir(parents=True, exist_ok=True)
    manifest = {'fingerprint': fingerprint, 'geometry': args.geometry,
                'pixel_scope': 'common observed top-left coverage' if args.geometry == 'crop_aligned' else 'legacy full-frame resize',
                'classes': classes, 'seed': 0, 'shot': 1, 'smoke': args.smoke,
                'pixel_methods': PIXEL_METHODS, 'image_methods': IMAGE_METHODS,
                'weights': 'fixed equal mean; unweighted median; raw distances',
                'calibration_data': 'none', 'counts': counts,
                'source_folders': {str(k): str(v) for k,v in folders.items()}}
    existing = out/'manifest.json'
    if existing.exists() and json.loads(existing.read_text())['fingerprint'] != fingerprint:
        raise SystemExit('Inputs/code/settings changed. Choose a new --output directory to avoid stale checkpoints.')
    atomic_json(existing, manifest)
    table(out/'geometry.csv', geometry_rows)
    print('Preflight:', counts, '\nOutput:', out, flush=True)
    print('No GPU inference, no TIFF, no fused NPY maps or large temporary files.', flush=True)
    if args.prepare_only:
        return
    metrics = {r: json.loads((folder/'metrics_seed=0.json').read_text()) for r,folder in folders.items()}
    image_rows, scores = image_evaluation(records, metrics, args.smoke)
    table(out/'image_metrics_per_class.csv', image_rows)
    table(out/'image_scores.csv', scores)
    pixel_rows = []
    for cls, items in records.items():
        total = sum(item['valid'][0]*item['valid'][1] for item in items)
        print(f'{cls}: {total:,} pixels; main arrays ~{total*24/1024**3:.2f} GiB plus overhead', flush=True)
        for method in PIXEL_METHODS:
            checkpoint = out/'checkpoints'/cls/(method+'.json')
            if checkpoint.exists():
                row = json.loads(checkpoint.read_text())
                print('Reuse checkpoint:', cls, method, flush=True)
            else:
                print('Evaluate:', cls, method, flush=True)
                row = {'class': cls, 'method': method,
                       **pixel_evaluation(items, method, args.geometry, args.chunk_size)}
                atomic_json(checkpoint, row)
                print('Saved:', row, flush=True)
            pixel_rows.append(row)
            table(out/'pixel_metrics_per_class.csv', pixel_rows)
    draw_cases(out, records, args.geometry)
    report(out, image_rows, pixel_rows, manifest)
    print('Completed. Open:', out/'report.html', flush=True)


if __name__ == '__main__':
    main()
