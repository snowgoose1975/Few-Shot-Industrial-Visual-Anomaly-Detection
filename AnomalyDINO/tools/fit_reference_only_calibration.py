"""Fit scales ONLY from the K selected train/good images. Never reads test data."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from functools import lru_cache

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def support_paths(data, cls, shot, seed):
    # Exactly the selection rule in src/detection.py; do not sample extra images.
    folder = data/cls/'train/good'
    selected = sorted(folder.iterdir())[seed*shot:(seed+1)*shot]
    if len(selected) != shot or any(not p.is_file() for p in selected):
        raise ValueError(f'Expected exactly {shot} support images: {cls}, seed {seed}')
    return selected


@lru_cache(maxsize=512)
def _file_digest(path, size, mtime_ns):
    """Cache content hashes, never use absolute paths as experiment identity."""
    return hashlib.sha256(Path(path).read_bytes()).digest()


def fingerprint(paths, resolution, shot, seed):
    h = hashlib.sha256(Path(__file__).read_bytes())
    for source in [ROOT/'src/backbones.py', ROOT/'src/utils.py']:
        h.update(source.read_bytes())
    weight = Path.home()/'.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
    if weight.exists():
        stat = weight.stat()
        h.update(_file_digest(str(weight),stat.st_size,stat.st_mtime_ns))
    h.update(str((resolution, shot, seed, ANGLES)).encode())
    for p in paths:
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def patch_footprints(shape, grid, resolution, angle):
    """Conservative source-image axis-aligned footprint of every rotated patch."""
    height, width = shape
    if height <= width:
        rh, rw = resolution, int(resolution*width/height)
    else:
        rh, rw = int(resolution*height/width), resolution
    if grid != (rh//14, rw//14):
        raise ValueError('Unexpected feature grid')
    yy, xx = np.indices(grid)
    x0 = xx.ravel()*14*width/rw-.5; x1 = (xx.ravel()+1)*14*width/rw-.5
    y0 = yy.ravel()*14*height/rh-.5; y1 = (yy.ravel()+1)*14*height/rh-.5
    corners = np.stack([np.stack([x0,y0],1), np.stack([x1,y0],1),
                        np.stack([x0,y1],1), np.stack([x1,y1],1)],1)
    matrix = cv2.invertAffineTransform(cv2.getRotationMatrix2D((width/2,height/2), angle, 1))
    source = corners@matrix[:,:2].T+matrix[:,2]
    low, high = source.min(1), source.max(1)
    boxes = np.concatenate([low,high],1)
    valid = (low[:,0]>=-.50001)&(low[:,1]>=-.50001)&(high[:,0]<=width-.49999)&(high[:,1]<=height-.49999)
    # Reject rotated border footprints that could contain reflected padding.
    return boxes, valid


def outside_box(boxes, box):
    x0,y0,x1,y1 = box
    return (boxes[:,2] < x0)|(boxes[:,0] > x1)|(boxes[:,3] < y0)|(boxes[:,1] > y1)


def nearest_distances(query, keys, device):
    import torch
    if not len(query) or not len(keys):
        raise ValueError('Empty held-out queries or admissible bank')
    q = torch.as_tensor(query, dtype=torch.float32, device=device)
    q = torch.nn.functional.normalize(q, dim=1)
    result = []
    with torch.inference_mode():
        for start in range(0,len(q),128):
            batch = q[start:start+128]
            best = torch.full((len(batch),), -float('inf'), device=device)
            for k in range(0,len(keys),8192):
                bank = torch.as_tensor(keys[k:k+8192],dtype=torch.float32,device=device)
                bank = torch.nn.functional.normalize(bank,dim=1)
                best = torch.maximum(best,(batch@bank.T).max(dim=1).values)
            result.append((1-best).clamp(0,2).cpu().numpy())
    return np.concatenate(result)


def heldout_groups(views, shot, shape, resolution):
    """Yield query view, query mask, bank mask; includes all provenance exclusions."""
    ids = np.concatenate([np.full(len(v['features']),v['source'],dtype=int) for v in views])
    if shot > 1:
        for view in views:
            if view['angle'] == 0:
                yield view, view['query_mask'], ids != view['source'], 'leave_one_image_out'
        return
    boxes = np.concatenate([v['boxes'] for v in views])
    valid = np.concatenate([v['valid'] for v in views])
    view = next(v for v in views if v['angle']==0)
    qbox = view['boxes']; height,width = shape
    rh = resolution if height<=width else int(resolution*height/width)
    rw = resolution if width<=height else int(resolution*width/height)
    # Four-by-four source-image blocks and a one-token guard band.
    guard_x,guard_y = 14*width/rw,14*height/rh
    for iy in range(4):
        for ix in range(4):
            block = (ix*width/4-.5,iy*height/4-.5,(ix+1)*width/4-.5,(iy+1)*height/4-.5)
            query = view['query_mask']&(qbox[:,0]>=block[0])&(qbox[:,1]>=block[1])&(qbox[:,2]<=block[2])&(qbox[:,3]<=block[3])
            guarded = (block[0]-guard_x,block[1]-guard_y,block[2]+guard_x,block[3]+guard_y)
            admissible = valid & outside_box(boxes,guarded)
            if query.any() and admissible.sum()>=16:
                yield view,query,admissible,f'block_{iy}_{ix}'


def fit_one(model, paths, shot, resolution, device):
    from src.utils import augment_image
    views = []
    source_shape = None
    for source,p in enumerate(paths):
        image = cv2.imread(str(p))
        if image is None:
            raise ValueError(f'Cannot read support: {p}')
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        source_shape = image.shape[:2]
        for angle,image_view in zip(ANGLES,augment_image(image)):
            tensor,grid = model.prepare_image(image_view)
            features = model.extract_features(tensor).astype('float32')
            query_mask = model.compute_background_mask(features,grid,threshold=10,masking_type=True) if angle==0 else np.zeros(len(features),dtype=bool)
            boxes,valid = patch_footprints(source_shape,grid,resolution,angle)
            views.append({'source':source,'angle':angle,'features':features,
                          'query_mask':query_mask,'boxes':boxes,'valid':valid})
    bank = np.concatenate([v['features'] for v in views])
    distances, audit = [], []
    for view, query_mask, bank_mask, group in heldout_groups(views,shot,source_shape,resolution):
        distance = nearest_distances(view['features'][query_mask],bank[bank_mask],device)
        distances.append(distance)
        audit.append({'group':group,'query_source':view['source'],
                      'queries':int(query_mask.sum()),'bank_patches':int(bank_mask.sum())})
    if not distances or sum(len(d) for d in distances)<16:
        raise ValueError('Too few valid reference-only held-out distances; refusing test-based fallback')
    values = np.concatenate(distances)
    center = float(np.median(values))
    spread = float(np.quantile(values,.75)-np.quantile(values,.25))
    fallback = spread <= max(abs(center)*1e-6,1e-8)
    if fallback:
        spread = max(float(values.std()),abs(center)*1e-6,1e-8)
    return {'center':center,'scale':spread,'scale_std_fallback':fallback,
            'normal_patch_distances':len(values),'groups':audit,
            'holdout':'leave_one_image_out' if shot>1 else 'spatial_block_with_rotation_provenance_exclusion',
            'caveat':'Reference-only heuristic, not an independent normal-image score distribution or a false-alarm guarantee. Transformer global context is shared in 1-shot.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--objects',nargs='+',required=True)
    parser.add_argument('--shot',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--resolutions',nargs='+',type=int,default=[224,448,896])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    if args.shot<1 or args.seed<0:
        parser.error('shot >= 1 and seed >= 0 required')
    import torch
    from src.backbones import get_model
    args.output.mkdir(parents=True,exist_ok=True)
    for res in args.resolutions:
        model = None
        for cls in args.objects:
            paths = support_paths(args.data_root.resolve(),cls,args.shot,args.seed)
            signature = fingerprint(paths,res,args.shot,args.seed)
            dest = args.output/f'{cls}_{res}.json'
            if dest.exists():
                if json.loads(dest.read_text())['fingerprint']!=signature:
                    raise ValueError(f'Stale calibration checkpoint: {dest}; choose a fresh output')
                print('Reuse reference calibration:',cls,res,flush=True);continue
            if model is None:
                model = get_model('dinov2_vits14',args.device,smaller_edge_size=res)
            np.random.seed(20261114);torch.manual_seed(20261114)
            result = fit_one(model,paths,args.shot,res,args.device)
            result.update(fingerprint=signature,shot=args.shot,seed=args.seed,resolution=res,
                          fingerprint_schema=2,
                          support_files=[str(p.resolve()) for p in paths],fit_inputs='selected train/good supports ONLY')
            temporary = dest.with_suffix('.json.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(dest)
            print('Saved reference calibration:',cls,res,'scale=',result['scale'],flush=True)
        if model is not None:
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()


if __name__=='__main__':main()
