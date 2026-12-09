"""CPU tests for exact K-shot selection and reference provenance exclusion."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from fit_reference_only_calibration import support_paths,patch_footprints,heldout_groups,outside_box,nearest_distances,ANGLES

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);folder=root/'cashew/train/good';folder.mkdir(parents=True)
    for i in range(24):(folder/f'{i:03d}.JPG').touch()
    assert [p.name for p in support_paths(root,'cashew',8,2)]==[f'{i:03d}.JPG' for i in range(16,24)]
    assert [p.name for p in support_paths(root,'cashew',1,0)]==['000.JPG']

shape=(224,224);grid=(16,16);views=[]
for angle in ANGLES:
    boxes,valid=patch_footprints(shape,grid,224,angle)
    views.append({'source':0,'angle':angle,'boxes':boxes,'valid':valid,
                  'features':np.ones((256,2),dtype='float32'),'query_mask':np.ones(256,dtype=bool)})
all_boxes=np.concatenate([v['boxes'] for v in views])
all_valid=np.concatenate([v['valid'] for v in views])
groups=list(heldout_groups(views,1,shape,224))
assert len(groups)==16
for view,qmask,allowed,name in groups:
    iy,ix=map(int,name.split('_')[1:])
    guarded=(ix*56-.5-14,iy*56-.5-14,(ix+1)*56-.5+14,(iy+1)*56-.5+14)
    assert not np.any(allowed&~outside_box(all_boxes,guarded))
    assert not np.any(allowed&~all_valid)
    # Exact original query patches themselves cannot remain as bank keys.
    assert not np.any(allowed[:256]&qmask)
assert not views[1]['valid'].all(), 'Rotated reflection-padding patches should be excluded'

multi=[]
for source,feature in [(0,[1.,0.]),(1,[0.,1.])]:
    for angle in [0,90]:
        multi.append({'source':source,'angle':angle,'features':np.tile(feature,(3,1)).astype('float32'),
                      'query_mask':np.ones(3,dtype=bool)})
bank=np.concatenate([v['features'] for v in multi])
ids=np.concatenate([np.full(3,v['source']) for v in multi])
for view,qmask,allowed,_ in heldout_groups(multi,2,shape,224):
    assert np.all(ids[allowed]!=view['source'])
    np.testing.assert_allclose(nearest_distances(view['features'][qmask],bank[allowed],'cpu'),1.,atol=1e-6)
print('Support selection, 16 block guards, rotated provenance exclusion and whole-image holdout tests passed.')
