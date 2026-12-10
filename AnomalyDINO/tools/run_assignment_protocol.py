"""Random-reference baseline with isolated source, support thresholds and full-frame metrics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']


def write_csv(path, rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def image_content_manifest(root, paths):
    """Record the relative filenames and bytes behind a prediction or metric."""
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def freeze_inputs(path, manifest, *, output_exists):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError(f'Inputs differ from {path}; choose a fresh output directory.')
    elif output_exists:
        raise ValueError(f'Existing outputs have no {path.name}; choose a fresh output directory.')
    else:
        temporary = path.with_suffix(f'.{uuid.uuid4().hex}.tmp')
        temporary.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)


def references(data,classes,shots,seeds):
    result={'selection':'uniform permutation without replacement; nested prefixes across shots',
            'data_root':str(data),'references':{},'support_sha256':{}}
    for cls in classes:
        names=sorted(p.name for p in (data/cls/'train/good').iterdir() if p.is_file())
        if len(names)<max(shots):raise ValueError(f'Too few normal references: {cls}')
        for seed in seeds:
            class_id=int.from_bytes(hashlib.sha256(cls.encode()).digest()[:4],'little')
            rng=np.random.default_rng(np.random.SeedSequence([seed,class_id]))
            chosen=[names[i] for i in rng.permutation(len(names))[:max(shots)]]
            for name in chosen:
                key=f'{cls}/{name}'
                if key not in result['support_sha256']:
                    result['support_sha256'][key]=hashlib.sha256((data/cls/'train/good'/name).read_bytes()).hexdigest()
            for shot in shots:result['references'][f'{cls}/{shot}/{seed}']=chosen[:shot]
    return result


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError(f'Snapshot patch anchor changed: {old[:75]}')
    return text.replace(old,new,1)


def snapshot_fingerprint(root):
    """Hash every file copied into the isolated snapshot and the patch driver."""
    files = [root/'run_anomalydino.py', root/'LICENSE', root/'requirements.txt',
             root/'tools/fit_reference_only_calibration.py', Path(__file__).resolve()]
    files.extend(path for path in (root/'src').rglob('*')
                 if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc')
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()
                       if item.is_relative_to(root) else item.name):
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else f'patch_driver/{path.name}'
        digest.update(name.encode('utf-8'))
        digest.update(b'\0')
        digest.update(path.read_bytes())
        digest.update(b'\0')
    return digest.hexdigest()


def snapshot(out):
    """Never edit source used by a currently running historical experiment."""
    dst=out/'source_snapshot'
    fingerprint = snapshot_fingerprint(ROOT)
    manifest = dst/'snapshot_manifest.json'
    if dst.exists():
        if not manifest.is_file():
            raise ValueError(f'Existing source snapshot has no freshness manifest; choose a fresh output: {out}')
        recorded = json.loads(manifest.read_text(encoding='utf-8'))
        if recorded.get('source_fingerprint') != fingerprint:
            raise ValueError(f'Existing source snapshot is stale; choose a fresh output: {out}')
        return dst
    tmp=out/f'source_snapshot.tmp.{os.getpid()}.{uuid.uuid4().hex}'
    tmp.mkdir();(tmp/'tools').mkdir()
    shutil.copytree(ROOT/'src',tmp/'src',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    for name in ['run_anomalydino.py','LICENSE','requirements.txt']:shutil.copy2(ROOT/name,tmp/name)
    shutil.copy2(ROOT/'tools/fit_reference_only_calibration.py',tmp/'tools/fit_reference_only_calibration.py')
    (tmp/'reference_selection.py').write_text('''import os,json
from pathlib import Path
def select_names(data,cls,shot,seed):
    manifest=json.loads(Path(os.environ['ANOMALYDINO_REFERENCE_MANIFEST']).read_text())
    if Path(data).resolve()!=Path(manifest['data_root']).resolve():raise ValueError('Dataset root differs')
    names=manifest['references'][f'{cls}/{shot}/{seed}']
    if len(names)!=shot or len(set(names))!=shot:raise ValueError('Invalid reference manifest')
    for name in names:
        expected=manifest.get('support_sha256',{}).get(f'{cls}/{name}')
        if expected is None:raise ValueError(f'Missing support hash: {cls}/{name}')
        actual=__import__('hashlib').sha256((Path(data)/cls/'train/good'/name).read_bytes()).hexdigest()
        if actual!=expected:raise ValueError(f'Support image content differs from manifest: {cls}/{name}')
    return names
''')
    path=tmp/'src/detection.py';text=path.read_text()
    text=replace_once(text,'img_ref_samples = sorted(os.listdir(img_ref_folder))[seed*n_ref_samples:(seed + 1)*n_ref_samples]',
                      'from reference_selection import select_names\n        img_ref_samples = select_names(data_root, object_name, n_ref_samples, seed)')
    text=replace_once(text,'    inference_times = {}' if '    inference_times = {}' not in text else '        inference_times = {}',
                      '        inference_times = {}\n        feature_times, scoring_times, preprocess_times = [], [], []\n        torch.cuda.reset_peak_memory_stats()')
    text=replace_once(text,'                features2 = model.extract_features(image_tensor2)',
                      '                if cuda_active: torch.cuda.synchronize()\n                feature_start = time.perf_counter()\n                preprocess_times.append(time.time()-start_time)\n                features2 = model.extract_features(image_tensor2)\n                if cuda_active: torch.cuda.synchronize()\n                feature_times.append(time.perf_counter()-feature_start)\n                scoring_start = time.perf_counter()')
    text=replace_once(text,'                anomaly_scores[f"{type_anomaly}/{img_test_nr}"] = mean_top1p(output_distances.flatten())',
                      '                anomaly_scores[f"{type_anomaly}/{img_test_nr}"] = mean_top1p(output_distances.flatten())\n                if cuda_active: torch.cuda.synchronize()\n                scoring_times.append(time.perf_counter()-scoring_start)')
    text=replace_once(text,'    return anomaly_scores, time_memorybank, inference_times','''    import json
    performance = {'feature_extraction_mean_s': float(np.mean(feature_times)),
                   'feature_extraction_std_s': float(np.std(feature_times)),
                   'scoring_mean_s': float(np.mean(scoring_times)),
                   'scoring_std_s': float(np.std(scoring_times)),
                   'read_preprocess_mean_s': float(np.mean(preprocess_times)),
                   'memory_bank_build_s': time_memorybank,
                   'memory_bank_vectors': int(knn_index.ntotal), 'feature_dimension': int(knn_index.d),
                   'memory_bank_vector_bytes': int(knn_index.ntotal*knn_index.d*4),
                   'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                   'peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved()),
                   'gpu': torch.cuda.get_device_name(), 'faiss_on_cpu': faiss_on_cpu,
                   'feature_scope': 'H2D + backbone + CPU feature transfer; excludes read/preprocess',
                   'score_scope': 'PCA mask + normalization + nearest neighbor + top1% aggregation',
                   'bank_scope': 'flat index vector storage; excludes Python copies/index overhead',
                   'peak_scope': 'after reference build; includes resident model, query allocations; excludes calibration job'}
    with open(f'{plots_dir}/performance_{object_name}_seed={seed}.json','w') as f:
        json.dump(performance,f,indent=2)
    return anomaly_scores, time_memorybank, inference_times''')
    # Include reference build in the allocated-memory peak rather than resetting at queries.
    text=text.replace('        torch.cuda.reset_peak_memory_stats()','')
    text=replace_once(text,'    with torch.inference_mode():',
                      "    cuda_active = torch.cuda.is_available() and str(getattr(model, 'device', 'cuda')).startswith('cuda')\n"
                      "    if cuda_active: torch.cuda.reset_peak_memory_stats()\n"
                      "    with torch.inference_mode():")
    guarded_sync = ('                if torch.cuda.is_available() and str(getattr(model, "device", "cuda")).startswith("cuda"):\n'
                    '                    torch.cuda.synchronize() # Synchronize CUDA kernels before measuring time')
    original_sync = '                torch.cuda.synchronize() # Synchronize CUDA kernels before measuring time'
    text=replace_once(text,guarded_sync if guarded_sync in text else original_sync,
                      '                if cuda_active: torch.cuda.synchronize()')
    text=text.replace("'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated()),",
                      "'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated()) if cuda_active else None,")
    text=text.replace("'peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved()),",
                      "'peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved()) if cuda_active else None,")
    text=text.replace("'gpu': torch.cuda.get_device_name(), 'faiss_on_cpu': faiss_on_cpu,",
                      "'gpu': torch.cuda.get_device_name() if cuda_active else 'CPU', 'faiss_on_cpu': faiss_on_cpu,")
    text=text.replace("'after reference build; includes resident model, query allocations; excludes calibration job'",
                      "'includes resident model, reference build and query allocations; excludes calibration job'")
    path.write_text(text)
    path=tmp/'run_anomalydino.py';text=path.read_text()
    text=replace_once(text,'first_image = os.listdir(f"{args.data_root}/{object_name}/train/good")[0]',
                      'from reference_selection import select_names\n                            '
                      'first_image = select_names(args.data_root, object_name, shot, seed)[0]')
    path.write_text(text)
    path=tmp/'tools/fit_reference_only_calibration.py';text=path.read_text()
    text=replace_once(text,'selected = sorted(folder.iterdir())[seed*shot:(seed+1)*shot]',
                      'from reference_selection import select_names\n    selected = [folder/name for name in select_names(data,cls,shot,seed)]')
    text=replace_once(text,'    distances, audit = [], []','''    distances, audit = [], []
    original_views = [v for v in views if v['angle']==0]
    held_maps = [np.zeros(v['query_mask'].shape,dtype=np.float64) for v in original_views]
    observed = [np.zeros(v['query_mask'].shape,dtype=bool) for v in original_views]''')
    text=replace_once(text,'        distances.append(distance)','''        distances.append(distance)
        held_maps[view['source']][query_mask] = distance
        observed[view['source']][query_mask] = True''')
    text=replace_once(text,'    values = np.concatenate(distances)','''    from src.utils import dists2map
    from PIL import Image
    image_scores, pixel_values = [], []
    for i,(p,view,flat) in enumerate(zip(paths,original_views,held_maps)):
        with Image.open(p) as image: shape=(image.height,image.width)
        tensor,grid=model.prepare_image(str(p))
        ordered=np.sort(flat)[::-1]
        image_scores.append(float(ordered[:max(1,int(len(flat)*.01))].mean()))
        pixel_values.append(dists2map(flat.reshape(grid),shape).ravel())
    pixel_threshold=float(np.quantile(np.concatenate(pixel_values),.99))
    values = np.concatenate(distances)''')
    text=replace_once(text,"    return {'center':center,'scale':spread,'scale_std_fallback':fallback,",'''    return {'image_threshold':max(image_scores), 'pixel_threshold':pixel_threshold,
            'support_image_scores':image_scores,
            'observed_foreground_fraction':[float(o.sum()/max(1,v['query_mask'].sum())) for o,v in zip(observed,original_views)],
            'threshold_policy':'image=max support held-out top1% score; pixel=99th percentile support held-out reconstructed pixels; anomaly iff score>threshold; fixed before test evaluation; no guaranteed FPR',
            'center':center,'scale':spread,'scale_std_fallback':fallback,''')
    path.write_text(text)
    import ast
    for p in tmp.rglob('*.py'):ast.parse(p.read_text())
    (tmp/'snapshot_manifest.json').write_text(
        json.dumps({'source_fingerprint':fingerprint},indent=2)+'\n', encoding='utf-8')
    tmp.rename(dst)
    return dst


def run_child(command,log,cwd,env):
    print('Run:', ' '.join(map(str,command)), '\nLog:',log,flush=True)
    with log.open('a') as f:subprocess.run(command,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def score_metrics(labels,scores,threshold):
    from sklearn.metrics import roc_auc_score,average_precision_score
    pred=scores>threshold
    tp=int(np.sum(pred&(labels==1)));fp=int(np.sum(pred&(labels==0)))
    fn=int(np.sum(~pred&(labels==1)));tn=int(np.sum(~pred&(labels==0)))
    return {'I_AUROC':float(roc_auc_score(labels,scores)),'I_AP':float(average_precision_score(labels,scores)),
            'I_F1_fixed':2*tp/max(1,2*tp+fp+fn),'I_FPR_fixed':fp/max(1,fp+tn),
            'TP':tp,'FP':fp,'FN':fn,'TN':tn},pred


def evaluation_functions(source_root):
    """Load evaluators from one source tree, even if another ``src`` package is cached."""
    previous_path = sys.path[:]
    previous_modules = {name:module for name,module in sys.modules.items()
                        if name == 'src' or name.startswith('src.')}
    for name in previous_modules:
        del sys.modules[name]
    sys.path.insert(0, str(source_root))
    try:
        from src.utils import dists2map
        from src.post_eval import _ranked_pixel_metrics
        return dists2map, _ranked_pixel_metrics
    finally:
        for name in [name for name in sys.modules if name == 'src' or name.startswith('src.')]:
            del sys.modules[name]
        sys.modules.update(previous_modules)
        sys.path[:] = previous_path


def evaluate_job(data,cls,res,shot,seed,pred_folder,param,out,source_root=None):
    from PIL import Image
    from scipy.ndimage import label
    dists2map, _ranked_pixel_metrics = evaluation_functions(Path(source_root or ROOT).resolve())
    files=sorted((data/cls/'test').glob('*/*.JPG'));items=[];scores=[];labels=[]
    for file in files:
        sample=file.relative_to(data/cls/'test')
        patch=np.load(pred_folder/'anomaly_maps'/f'seed={seed}'/cls/'test'/sample.with_suffix('.npy'))
        ordered=np.sort(patch.ravel())[::-1];scores.append(float(ordered[:max(1,int(len(ordered)*.01))].mean()))
        with Image.open(file) as im:shape=(im.height,im.width)
        gt=None if sample.parts[0]=='good' else data/cls/'ground_truth'/sample.with_suffix('.png')
        labels.append(int(gt is not None));items.append((sample,file,shape,gt))
    labels=np.array(labels);scores=np.array(scores)
    metric,pred=score_metrics(labels,scores,param['image_threshold'])
    decisions=[]
    for i,(sample,file,shape,gt) in enumerate(items):
        decisions.append({'class':cls,'sample':sample.as_posix(),'label':int(labels[i]),'score':float(scores[i]),
                          'threshold':param['image_threshold'],'outcome':('T' if pred[i]==labels[i] else 'F')+('P' if pred[i] else 'N')})
    write_csv(out/'image_decisions.csv',decisions)
    n=sum(s[0]*s[1] for _,_,s,_ in items)
    flat=np.empty(n,dtype=np.float64);weights=np.zeros(n,dtype=np.float64);offset=regions=0
    for sample,file,shape,gt in items:
        patch=np.load(pred_folder/'anomaly_maps'/f'seed={seed}'/cls/'test'/sample.with_suffix('.npy'))
        m=dists2map(patch,shape);stop=offset+m.size;flat[offset:stop]=m.ravel()
        if gt is not None:
            g=np.asarray(Image.open(gt))>0
            if g.shape!=shape or not g.any():raise ValueError(f'Invalid GT: {gt}')
            components,count=label(g,np.ones((3,3),dtype=int));sizes=np.bincount(components.ravel());lookup=np.zeros(len(sizes));lookup[1:]=1/sizes[1:]
            weights[offset:stop]=lookup[components.ravel()];regions+=count
        offset=stop
    tp=fp=fn=tn=0
    for i in range(0,n,500000):
        positive=weights[i:i+500000]>0;decision=flat[i:i+500000]>param['pixel_threshold']
        tp+=int(np.sum(decision&positive));fp+=int(np.sum(decision&~positive))
        fn+=int(np.sum(~decision&positive));tn+=int(np.sum(~decision&~positive))
    print(f'{cls}/{res}/{shot}/{seed}: exact full-frame pixel ranking',flush=True)
    pro,auc,_unused_oracle_f1,ap=_ranked_pixel_metrics(flat,weights,regions,include_ap=True)
    metric.update(P_AUROC=auc,P_AP=ap,AUPRO_0_3=pro,P_F1_fixed=2*tp/max(1,2*tp+fp+fn),P_FPR_fixed=fp/max(1,fp+tn),
                  image_threshold=param['image_threshold'],pixel_threshold=param['pixel_threshold'],
                  class_name=cls,resolution=res,shot=shot,seed=seed,geometry='legacy full frame; official full masks; no ROI exclusion',
                  prediction_folder=str(pred_folder))
    (out/'metrics.json').write_text(json.dumps(metric,indent=2))


def summarize(out,classes):
    rows=[];performance=[]
    for p in sorted(out.glob('*/*-shot_seed=*/*/metrics.json')):
        row=json.loads(p.read_text());rows.append(row)
        perf=Path(row['prediction_folder'])/f'performance_{row["class_name"]}_seed={row["seed"]}.json'
        if perf.exists():performance.append({'class':row['class_name'],'resolution':row['resolution'],'shot':row['shot'],'seed':row['seed'],**json.loads(perf.read_text())})
    write_csv(out/'all_metrics.csv',rows);write_csv(out/'efficiency.csv',performance)
    summary=[]
    for res,shot in sorted({(r['resolution'],r['shot']) for r in rows}):
        by_seed=[]
        for seed in sorted({r['seed'] for r in rows if r['resolution']==res and r['shot']==shot}):
            group=[r for r in rows if (r['resolution'],r['shot'],r['seed'])==(res,shot,seed)]
            if {r['class_name'] for r in group}!=set(classes):continue
            keys=['I_AUROC','I_AP','I_F1_fixed','I_FPR_fixed','P_AUROC','P_AP','AUPRO_0_3','P_F1_fixed','P_FPR_fixed']
            by_seed.append({k:float(np.mean([r[k] for r in group])) for k in keys})
        if by_seed:
            entry={'resolution':res,'shot':shot,'completed_seeds':len(by_seed)}
            for key in by_seed[0]:
                entry[key+'_mean']=float(np.mean([r[key] for r in by_seed]))
                entry[key+'_std']=float(np.std([r[key] for r in by_seed],ddof=1)) if len(by_seed)>1 else None
            summary.append(entry)
    write_csv(out/'summary_by_shot.csv',summary)


def qualitative(data,out,classes,source_root=None):
    """20 actual image-level FP/FN, chosen only AFTER frozen-threshold evaluation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    dists2map, _ = evaluation_functions(Path(source_root or ROOT).resolve())
    buckets={}
    for cls in classes:
        job=out/'448/1-shot_seed=0'/cls
        if not (job/'metrics.json').exists():return
        with (job/'image_decisions.csv').open(encoding='utf-8-sig') as f:
            errors=[r for r in csv.DictReader(f) if r['outcome'].startswith('F')]
        errors.sort(key=lambda r:abs(float(r['score'])-float(r['threshold'])),reverse=True)
        buckets[cls]=errors
    chosen=[]
    while len(chosen)<20 and any(buckets.values()):
        for cls in classes:
            if buckets[cls] and len(chosen)<20:chosen.append(buckets[cls].pop(0))
    dest=out/'qualitative_448_1shot_seed0';dest.mkdir(exist_ok=True)
    for row in chosen:
        cls,sample=row['class'],Path(row['sample'])
        metric=json.loads((out/'448/1-shot_seed=0'/cls/'metrics.json').read_text())
        image=Image.open(data/cls/'test'/sample).convert('RGB');shape=(image.height,image.width)
        gt=np.zeros(shape,dtype=bool) if sample.parts[0]=='good' else np.asarray(Image.open(data/cls/'ground_truth'/sample.with_suffix('.png')))>0
        patch=np.load(Path(metric['prediction_folder'])/'anomaly_maps/seed=0'/cls/'test'/sample.with_suffix('.npy'))
        score=dists2map(patch,shape);binary=score>metric['pixel_threshold']
        display=image.copy();display.thumbnail((400,400))
        mask=np.asarray(Image.fromarray(gt.astype('uint8')).resize(display.size,Image.Resampling.NEAREST))>0
        prediction=np.asarray(Image.fromarray(binary.astype('uint8')).resize(display.size,Image.Resampling.NEAREST))>0
        fig,axes=plt.subplots(1,4,figsize=(12,3.6));axes[0].imshow(display);axes[0].set_title('Input')
        axes[1].imshow(mask,cmap='gray',vmin=0,vmax=1);axes[1].set_title('Official ground truth')
        heat=axes[2].imshow(np.asarray(Image.fromarray(score).resize(display.size)),cmap='turbo',vmin=0)
        axes[2].set_title('Anomaly score');fig.colorbar(heat,ax=axes[2],fraction=.045)
        axes[3].imshow(prediction,cmap='gray',vmin=0,vmax=1);axes[3].set_title(f'Binary: pixel t={metric["pixel_threshold"]:.4f}')
        for ax in axes:ax.axis('off')
        fig.suptitle(f'{cls}/{sample} | image {row["outcome"]} | support-only fixed thresholds')
        fig.tight_layout();name=f'{cls}_{sample.parent.name}_{sample.stem}.jpg'
        fig.savefig(dest/name,dpi=120);plt.close(fig)
        row.update(figure=name,GT_area_fraction=float(gt.mean()),observed_type='normal image false alarm' if row['outcome']=='FP' else ('tiny-defect miss' if gt.mean()<.001 else 'defective image below support threshold'),
                   cause_verified_by_review='',review_notes='')
    write_csv(dest/'error_causes_for_review.csv',chosen)
    print(f'Saved {len(chosen)} FP/FN four-panel figures; cause labels require human review.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--objects',nargs='+',choices=CLASSES,default=CLASSES)
    parser.add_argument('--shots',nargs='+',type=int,default=[1,2,4,8])
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--resolutions',nargs='+',type=int,default=[448])
    parser.add_argument('--stage',choices=['prepare','predict','evaluate','all'],default='all')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--reference-manifest',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results_assignment/random_reference_v1')
    args=parser.parse_args();data=args.data_root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.reference_manifest:
        frozen=json.loads(args.reference_manifest.read_text(encoding='utf-8'))
        selected={f'{cls}/{shot}/{seed}':frozen['references'][f'{cls}/{shot}/{seed}']
                  for cls in args.objects for shot in args.shots for seed in args.seeds}
        for key,names in selected.items():
            cls,shot,_=key.split('/')
            reserved={Path(name).name for name in frozen['calibration'][cls]}
            if len(names)!=int(shot) or len(set(names))!=len(names) or reserved.intersection(names):
                raise ValueError(f'Invalid frozen course reference selection: {key}')
            for name in names:
                if Path(name).name!=name or hashlib.sha256((data/cls/'train/good'/name).read_bytes()).hexdigest()!=frozen['support_sha256'][f'{cls}/{name}']:
                    raise ValueError(f'Support image differs from course manifest: {cls}/{name}')
        manifest={**frozen,'references':selected,'data_root':str(data)}
    else:
        manifest=references(data,args.objects,args.shots,args.seeds)
    mp=out/'reference_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise ValueError('Reference plan differs; choose another output')
    test_images = {cls: sorted((data/cls/'test').glob('*/*.JPG')) for cls in args.objects}
    if any(not files for files in test_images.values()):
        raise ValueError('Missing test JPGs; check the prepared VisA view.')
    prediction_inputs = {
        'device': args.device,
        'test_images': {cls: image_content_manifest(data/cls/'test', files)
                        for cls, files in test_images.items()},
    }
    freeze_inputs(out/'prediction_inputs.json', prediction_inputs,
                  output_exists=(out/'source_snapshot'/'results_VisA').exists())
    mp.write_text(json.dumps(manifest,indent=2));src=snapshot(out)
    env={**os.environ,'ANOMALYDINO_REFERENCE_MANIFEST':str(mp)}
    print('Random reference manifest:',mp,'\nIsolated source:',src,flush=True)
    if args.stage=='prepare':return
    if args.stage in ('evaluate', 'all'):
        masks = {
            cls: image_content_manifest(data/cls/'ground_truth',
                                        [data/cls/'ground_truth'/file.relative_to(data/cls/'test').with_suffix('.png')
                                         for file in files if file.parent.name != 'good'])
            for cls, files in test_images.items()
        }
        freeze_inputs(out/'evaluation_inputs.json', masks,
                      output_exists=any(out.glob('*/*-shot_seed=*/*/metrics.json')))
    for shot in args.shots:
        for seed in args.seeds:
            for res in args.resolutions:
                for cls in args.objects:
                    job=out/f'{res}/{shot}-shot_seed={seed}/{cls}';job.mkdir(parents=True,exist_ok=True)
                    pred=src/'results_VisA'/f'dinov2_vits14_{res}'/f'{shot}-shot_preprocess=agnostic_random_{cls}'
                    if args.stage in ['predict','all']:
                        complete=(pred/f'performance_{cls}_seed={seed}.json').exists()
                        if complete:
                            for image in test_images[cls]:
                                p=pred/'anomaly_maps'/f'seed={seed}'/cls/'test'/image.relative_to(data/cls/'test').with_suffix('.npy')
                                try:np.load(p,allow_pickle=False)
                                except (OSError,ValueError,EOFError):complete=False;break
                        if not complete:
                            run_child([sys.executable,'-u',str(src/'run_anomalydino.py'),'--data_root',str(data),'--dataset','VisA','--objects',cls,
                                       '--shots',str(shot),'--just_seed',str(seed),'--resolution',str(res),'--preprocess','agnostic',
                                       '--faiss_on_cpu','--no-save_examples','--predict_only','--warmup_iters','5','--device',args.device,'--tag',f'random_{cls}'],job/'prediction.log',src,env)
                    if args.stage in ['evaluate','all']:
                        if not (job/'metrics.json').exists():
                            run_child([sys.executable,'-u',str(src/'tools/fit_reference_only_calibration.py'),'--data-root',str(data),'--objects',cls,
                                       '--shot',str(shot),'--seed',str(seed),'--resolutions',str(res),'--output',str(job/'support_thresholds'),'--device',args.device],job/'threshold.log',src,env)
                            param=json.loads((job/'support_thresholds'/f'{cls}_{res}.json').read_text())
                            evaluate_job(data,cls,res,shot,seed,pred,param,job,source_root=src)
                        summarize(out,args.objects)
    if args.stage in ['evaluate','all']:qualitative(data,out,args.objects,source_root=src)
    print('Completed requested stage:',args.stage,'Output:',out,flush=True)


if __name__=='__main__':main()
