"""Freeze the updated course split and run the CPU nearest-template baseline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)


def read_split(root):
    with (root/'split_csv/1cls.csv').open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def prepare(root):
    rows = read_split(root)
    plan = dict(selection='uniform permutation after reserving the first 20 sorted normal train filenames',
                references={}, calibration={}, support_sha256={}, calibration_sha256={})
    for cls in CLASSES:
        folders = sorted((r['image'] for r in rows if r['object'] == cls
                          and r['split'] == 'train' and r['label'] == 'normal'),
                         key=lambda item: Path(item).name)
        holdout, pool = folders[:20], folders[20:]
        plan['calibration'][cls] = holdout
        for path in holdout:
            plan['calibration_sha256'][path] = hashlib.sha256((root/path).read_bytes()).hexdigest()
        class_id = int.from_bytes(hashlib.sha256(cls.encode()).digest()[:4], 'little')
        for seed in SEEDS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, class_id]))
            chosen = [pool[i] for i in rng.permutation(len(pool))[:max(SHOTS)]]
            for path in chosen:
                name = Path(path).name
                plan['support_sha256'][f'{cls}/{name}'] = hashlib.sha256((root/path).read_bytes()).hexdigest()
            for shot in SHOTS:
                plan['references'][f'{cls}/{shot}/{seed}'] = [Path(p).name for p in chosen[:shot]]
    return plan


def load_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Unable to decode {path}')
    return image


def image_size(image):
    height, width = image.shape
    ratio = 448/min(height, width)
    return cv2.resize(image, (int(width*ratio), int(height*ratio)), interpolation=cv2.INTER_AREA)


def predict(image, references, jobs):
    resized = image_size(image)
    maps = [cv2.absdiff(resized, cv2.resize(ref, resized.shape[::-1], interpolation=cv2.INTER_AREA))
            for ref in references]
    distances = [m.mean() for m in maps]
    predicted = {}
    for key, indices in jobs.items():
        i = min(indices, key=distances.__getitem__)
        if i not in predicted:
            heat = cv2.GaussianBlur(maps[i], (5, 5), 0)
            flat = heat.ravel()
            k = max(1, len(flat)//100)
            score = np.partition(flat, len(flat)-k)[-k:].mean()/255
            predicted[i] = (heat, float(score))
    return {key: predicted[min(indices, key=distances.__getitem__)] for key, indices in jobs.items()}


def run(root, plan, out, classes, shots, seeds):
    rows = read_split(root)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'per_class_seed.csv').open('x', newline='', encoding='utf-8') as stream:
        columns = ['class','shot','seed','images','I_AUROC','P_AUROC','image_threshold','I_FPR','I_recall',
                   'shared_cpu_inference_ms_per_image','peak_gpu_bytes']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for cls in classes:
            train = {Path(r['image']).name:r['image'] for r in rows if r['object']==cls
                     and r['split']=='train' and r['label']=='normal'}
            tests = [r for r in rows if r['object']==cls and r['split']=='test']
            keys = [(shot,seed) for shot in shots for seed in seeds]
            names = sorted({n for shot,seed in keys for n in plan['references'][f'{cls}/{shot}/{seed}']})
            holdout = plan['calibration'][cls]
            assert not set(names)&{Path(p).name for p in holdout}
            refs = [load_image(root/train[n]) for n in names]
            jobs = {key:[names.index(n) for n in plan['references'][f'{cls}/{key[0]}/{key[1]}']] for key in keys}
            calibration = [predict(load_image(root/p),refs,jobs) for p in holdout]
            thresholds = {key:float(np.quantile([r[key][1] for r in calibration], .95, method='higher')) for key in keys}
            hist = {key:np.zeros((2,256),dtype=np.int64) for key in keys}
            scores = {key:[] for key in keys}
            labels, seconds = [], 0.
            for row in tests:
                started = perf_counter()
                image = load_image(root/row['image'])
                predictions = predict(image,refs,jobs)
                seconds += perf_counter()-started
                bad = row['label']!='normal'
                labels.append(bad)
                mask = load_image(root/row['mask'])>0 if bad else None
                if bad and mask.shape != image.shape:
                    raise ValueError(f'Image/mask shape mismatch: {row["image"]}')
                cache = {}
                for key,(heat,score) in predictions.items():
                    scores[key].append(score)
                    if id(heat) not in cache:
                        full = cv2.resize(heat,image.shape[::-1],interpolation=cv2.INTER_NEAREST)
                        total = np.bincount(full.ravel(),minlength=256)
                        positive = np.bincount(full[mask],minlength=256) if bad else np.zeros(256,dtype=np.int64)
                        cache[id(heat)] = total-positive,positive
                    hist[key] += cache[id(heat)]
            truth = np.asarray(labels)
            for shot,seed in keys:
                key = shot,seed
                neg,pos = hist[key]
                auc = np.dot(pos.astype(float),np.cumsum(neg)-.5*neg)/(float(pos.sum())*neg.sum())
                decision = np.asarray(scores[key])>thresholds[key]
                writer.writerow(dict(zip(columns,[cls,shot,seed,len(tests),roc_auc_score(truth,scores[key]),
                    auc,thresholds[key],decision[~truth].mean(),decision[truth].mean(),
                    seconds*1000/len(tests),0])))
            stream.flush()
            print(f'{cls}: {len(tests)} tests, {len(keys)} settings complete',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run'))
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--objects',nargs='+',choices=CLASSES,default=CLASSES)
    parser.add_argument('--shots',nargs='+',type=int,choices=SHOTS,default=SHOTS)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    if args.stage=='prepare':
        args.manifest.parent.mkdir(parents=True,exist_ok=True)
        with args.manifest.open('x',encoding='utf-8') as stream:
            json.dump(prepare(args.data_root),stream,indent=2)
    else:
        if args.output is None:
            parser.error('--output is required for run')
        plan = json.loads(args.manifest.read_text(encoding='utf-8'))
        if prepare(args.data_root) != plan:
            raise ValueError('VisA references or calibration files differ from the frozen manifest')
        run(args.data_root,plan,args.output,args.objects,args.shots,args.seeds)


if __name__=='__main__':
    main()
