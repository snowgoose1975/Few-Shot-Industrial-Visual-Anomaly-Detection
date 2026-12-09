"""CPU checks for random manifests, fixed thresholds and instrumented snapshots."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_assignment_protocol import (references,snapshot,snapshot_fingerprint,score_metrics,
                                     evaluation_functions,evaluate_job)

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);data=root/'data'
    folder=data/'toy/train/good';folder.mkdir(parents=True)
    for i in range(24):Image.new('RGB',(28,28),(40+i*4,50,60)).save(folder/f'{i:03d}.JPG')
    a=references(data,['toy'],[1,2,4,8],[0,1,2])
    assert a==references(data,['toy'],[1,2,4,8],[0,1,2])
    for seed in [0,1,2]:
        eight=a['references'][f'toy/8/{seed}'];assert len(set(eight))==8
        for shot in [1,2,4]:assert a['references'][f'toy/{shot}/{seed}']==eight[:shot]
    assert len({tuple(a['references'][f'toy/8/{s}']) for s in [0,1,2]})==3
    for kind in ['good','bad']:
        p=data/'toy/test'/kind;p.mkdir(parents=True)
        Image.new('RGB',(28,28),(120,60,70)).save(p/'sample.JPG')
    manifest=root/'manifest.json';manifest.write_text(json.dumps(a))
    source=snapshot(root)
    snapshot_dists2map,_=evaluation_functions(source)
    assert Path(snapshot_dists2map.__code__.co_filename).resolve().is_relative_to(source.resolve())
    snapshot_manifest=json.loads((source/'snapshot_manifest.json').read_text())
    assert snapshot_manifest['source_fingerprint']==snapshot_fingerprint(Path(__file__).resolve().parents[1])
    with patch('run_assignment_protocol.snapshot_fingerprint',return_value='changed-source'):
        try:snapshot(root)
        except ValueError as error:assert 'stale' in str(error)
        else:raise AssertionError('Stale source snapshots must require a fresh output directory')
    text=(source/'src/detection.py').read_text()
    assert 'select_names(data_root, object_name, n_ref_samples, seed)' in text
    assert 'seed*n_ref_samples:(seed + 1)*n_ref_samples' not in text
    sys.path.insert(0,str(source))
    spec=importlib.util.spec_from_file_location('assignment_snapshot_detector',source/'src/detection.py')
    detector=importlib.util.module_from_spec(spec);spec.loader.exec_module(detector)
    class Model:
        def prepare_image(self,image):return image,(2,2)
        def extract_features(self,image):return np.array([[1,.1,.2],[.1,1,.2],[.2,.1,1],[.5,.3,.1]],dtype='float32')
        def compute_background_mask(self,features,grid,**kwargs):return np.ones(len(features),dtype=bool)
    output=root/'pred';output.mkdir()
    with patch.dict(os.environ,{'ANOMALYDINO_REFERENCE_MANIFEST':str(manifest)}), \
         patch('torch.cuda.is_available',return_value=False), \
         patch('torch.cuda.synchronize') as synchronize, \
         patch('torch.cuda.reset_peak_memory_stats') as reset_peak:
        detector.run_anomaly_detection(Model(),'toy',str(data),1,{'toy':['bad']},str(output),
                                       masking=False,rotation=False,faiss_on_cpu=True,save_examples=False)
        synchronize.assert_not_called();reset_peak.assert_not_called()
    upstream_detection = (Path(__file__).resolve().parents[1]/'src/detection.py').read_text()
    assert 'if torch.cuda.is_available() and str(getattr(model, "device", "cuda")).startswith("cuda"):' in upstream_detection
    perf=json.loads((output/'performance_toy_seed=0.json').read_text())
    assert perf['memory_bank_vectors']==4 and perf['memory_bank_vector_bytes']==48
    assert perf['feature_extraction_mean_s']>=0 and perf['scoring_mean_s']>=0
    assert perf['gpu']=='CPU' and perf['peak_gpu_allocated_bytes'] is None
    assert len(list(output.rglob('*.npy')))==2
    masks=data/'toy/ground_truth/bad';masks.mkdir(parents=True)
    mask=np.zeros((28,28),dtype='uint8');mask[10:12,10:12]=255
    Image.fromarray(mask).save(masks/'sample.png')
    metric_dir=root/'evaluation';metric_dir.mkdir()
    evaluate_job(data,'toy',224,1,0,output,{'image_threshold':.01,'pixel_threshold':.01},metric_dir,
                 source_root=source)
    official=json.loads((metric_dir/'metrics.json').read_text())
    assert official['FN']==1 and official['FP']==0
    assert official['P_F1_fixed']==0 and official['P_FPR_fixed']==0

metric,decision=score_metrics(np.array([0,0,1,1]),np.array([.1,.4,.3,.8]),.5)
assert metric['TP']==1 and metric['TN']==2 and metric['FN']==1 and metric['FP']==0
assert metric['I_FPR_fixed']==0 and metric['I_F1_fixed']==2/3
print('Random selection/nesting, isolated prediction telemetry and fixed-threshold tests passed.')
