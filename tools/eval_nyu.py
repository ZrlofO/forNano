"""Workstation accuracy benchmark for the five packaged weights (not a speed test)."""
import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import NAMES, RUNTIMES, inference_mode, load_model

PIXELS = np.s_[27:283,25:361]
GRID = np.s_[32:280,32:360]


def patches(x):
    return np.lib.stride_tricks.sliding_window_view(x[GRID], (8,8))[::16,::16].reshape(-1,64)


def target(depth, a, b):
    valid = (depth >= 500) & (depth <= 10000)
    gt = depth[PIXELS][valid[PIXELS]].astype(np.float64)/1000
    ordered = np.sort(patches(np.where(valid,depth,np.inf)),axis=1)
    n = np.isfinite(ordered).sum(1)
    lo, mid, hi = (ordered[np.arange(len(n)), (n-1).clip(min=0)*k//4] for k in (1,2,3))
    near, far = np.where(mid[a]<mid[b],a,b), np.where(mid[a]<mid[b],b,a)
    keep = (n[near]>=48) & (n[far]>=48) & (hi[near]<lo[far]) & (mid[far]>=1.1*mid[near])
    return valid[PIXELS], gt, near[keep], far[keep]


def score(pred, truth):
    valid,gt,near,far = truth
    if pred.shape != (288,384) or not np.isfinite(pred).all() or not len(gt):
        raise ValueError('invalid prediction or depth target')
    d = pred[PIXELS][valid].astype(np.float64)
    d -= d.mean()
    inv = 1/gt
    slope = (d @ (inv-inv.mean()))/max(d @ d,1e-12)
    aligned = 1/np.clip(slope*d+inv.mean(),.1,2.)
    foreground = gt <= np.quantile(gt,.2)
    guess = pred[PIXELS][valid] >= np.quantile(pred[PIXELS],.8)
    levels = patches(pred).mean(1)
    return [(levels[near]<=levels[far]).sum(), len(near), np.mean(abs(aligned-gt)/gt),
            (foreground & guess).sum()/(foreground | guess).sum()]


@inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--labeled',type=Path,required=True)
    ap.add_argument('--split',type=Path,required=True)
    ap.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    ap.add_argument('--runtime',choices=RUNTIMES,default='table6')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    for path,alg,expected in ((args.labeled,'md5','520609c519fba3ba5ac58c8fefcc3530'),
                              (args.split,'sha256','6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee')):
        with path.open('rb') as f:
            if hashlib.file_digest(f,alg).hexdigest() != expected:
                raise ValueError('unexpected NYUv2 source: {}'.format(path))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    models = {n:load_model(n,args.device,runtime=args.runtime) for n in NAMES}
    xy = np.mgrid[0:248-7:16,0:328-7:16].reshape(2,-1).T
    a,b = np.triu_indices(len(xy),1)
    local = pdist(xy)<=64
    grouped = {n:defaultdict(list) for n in NAMES}
    indices = loadmat(args.split)['testNdxs'].ravel().astype(int)-1
    if len(set(indices)) != 654 or len(indices)!=654:
        raise ValueError('wrong official test split')
    with h5py.File(args.labeled) as f:
        for i in indices:
            room = ''.join(map(chr,f[f['scenes'][0,i]][:].ravel()))
            rgb = np.asarray(Image.fromarray(f['images'][i].T).resize((384,288),Image.Resampling.BILINEAR))
            depth = np.array(Image.fromarray(f['depths'][i].T).resize((384,288),Image.Resampling.NEAREST))
            t = target(np.rint(depth*1000).astype(np.int32),a[local],b[local])
            x = torch.from_numpy(rgb.transpose(2,0,1).copy())[None].to(args.device).float()/255
            for name, net in models.items():
                grouped[name][room].append(score(net(x)[0,0].cpu().numpy(),t))
    results = []
    for name, rooms in grouped.items():
        if len(rooms)!=215 or sum(map(len,rooms.values()))!=654:
            raise ValueError('incomplete room coverage')
        means = []
        for values in rooms.values():
            err,pairs,ar,iou = np.asarray(values).T
            means.append([err.sum()/pairs.sum(),ar.mean(),iou.mean()])
        flip,ar,iou = np.mean(means,axis=0)
        results.append(dict(model=name,runtime=args.runtime,frames=654,rooms=215,local_GT_flip=flip,AbsRel=ar,qIoU=iou))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(args.out)


if __name__ == '__main__':
    main()
