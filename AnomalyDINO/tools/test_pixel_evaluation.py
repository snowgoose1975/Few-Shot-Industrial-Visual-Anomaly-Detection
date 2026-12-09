"""Numerically compare bounded evaluation with the original PRO and sklearn."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,precision_recall_curve,average_precision_score
from src.post_eval import _ranked_pixel_metrics,compute_pro,trapezoid

for seed in range(6):
    rng=np.random.default_rng(seed)
    gt=np.zeros((3,12,15),dtype=np.uint8)
    gt[0,2:5,3:7]=1;gt[0,8:10,10:12]=1;gt[1,3:8,5:9]=1
    score=rng.random(gt.shape)
    if seed==0:score[:]=.5
    if seed%2:score=np.round(score,1)
    weights=np.zeros(gt.shape)
    regions=0
    for i in range(len(gt)):
        components,count=label(gt[i],np.ones((3,3),dtype=int))
        for j in range(1,count+1):
            mask=components==j;weights[i][mask]=1/mask.sum()
        regions+=count
    curve=compute_pro(list(score),list(gt))
    expected_pro=trapezoid(*curve,x_max=.3)/.3
    expected_auc=roc_auc_score(gt.ravel(),score.ravel())
    p,r,_=precision_recall_curve(gt.ravel(),score.ravel())
    expected_f1=np.max(np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r>0))
    for chunk in [1,7,100,10000]:
        actual=_ranked_pixel_metrics(score.ravel(),weights.ravel(),regions,chunk_size=chunk)
        np.testing.assert_allclose(actual,[expected_pro,expected_auc,expected_f1],atol=1e-7,rtol=1e-7)
        with_ap=_ranked_pixel_metrics(score.ravel(),weights.ravel(),regions,chunk_size=chunk,include_ap=True)
        np.testing.assert_allclose(with_ap, [expected_pro,expected_auc,expected_f1,
                                           average_precision_score(gt.ravel(),score.ravel())], atol=1e-7,rtol=1e-7)
print('\n24 tie/chunk-boundary/random comparisons passed.')
