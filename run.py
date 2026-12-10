"""
tar -xzf superdepth-nano-streamlit.tar.gz
cd superdepth-nano
sudo apt install ffmpeg
python3 -m pip install --user -r requirements-nano-ui.txt
python3 -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 \
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from zipdepth_arch import MODEL_CONFIGS, ZipDepth

HERE = Path(__file__).resolve().parent
NAMES = ('base', 'r0', 'fd', 'r2', 'superdepth', 'base_npu', 'superdepth_npu',
         'superdepth_120_216', 'superdepth_120_216_npu')


def build(name):
    MODEL_CONFIGS['dq'] = dict(MODEL_CONFIGS['base'], dims=[48, 96, 160, 256])
    MODEL_CONFIGS['superdepth'] = dict(MODEL_CONFIGS['base'], dims=[48, 96, 96, 160])
    MODEL_CONFIGS['superdepth_120_216'] = dict(MODEL_CONFIGS['base'], dims=[48, 96, 120, 216])
    variant = name[:-4] if name.endswith('_npu') else name
    model = ZipDepth('dq' if variant in ('r0', 'fd', 'r2') else variant,
                     upsample_unfold=not name.endswith('_npu')).eval()
    model.encoder.fuse()
    return model


def load_model(name, device):
    model = build(name)
    with np.load(str(HERE/'models'/(name+'.npz')), allow_pickle=False) as data:
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files}, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=NAMES, default='fd')
    parser.add_argument('--image', default=str(HERE/'example.jpg'))
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable: install the NVIDIA PyTorch wheel matching JetPack')
    model = load_model(args.model, args.device)
    img = cv2.imread(args.image)
    if img is None:
        parser.error('cannot read image: '+args.image)
    rgb = cv2.cvtColor(cv2.resize(img,(384,288)),cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0).to(args.device).float()/255
    for _ in range(5):
        y = model(x)
    gpu = args.device=='cuda'
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        y = model(x)
        if gpu:
            torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    depth = y[0,0].cpu().numpy()
    if depth.shape!=(288,384) or not np.isfinite(depth).all():
        raise ValueError('invalid depth output')
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(str(args.out/(args.model+'.npy')),depth)
    vis = cv2.normalize(depth,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    if not cv2.imwrite(str(args.out/(args.model+'.png')),vis):
        raise IOError('cannot save depth map')
    stats = dict(model=args.model,device=args.device,runs=args.runs,p50_ms=float(np.median(times)),
                 p95_ms=float(np.percentile(times,95)),
                 torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
    (args.out/(args.model+'.json')).write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    main()
