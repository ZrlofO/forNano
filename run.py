"""Batch-one fused FP32 image inference and median-latency benchmark."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from zipdepth_arch import MODEL_CONFIGS, ZipDepth

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / 'manifest.json').read_text())
NAMES = tuple(MODELS)
DEFAULT = 'spatialdist_3.4M'
SIZE = 384
RUNTIMES = ('table6', 'nano')
RELEASE_SHA = 'a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65'
inference_mode = getattr(torch, 'inference_mode', torch.no_grad)


def require_release(name):
    key = 'source_sha256' if name == 'base' else 'parent_sha256'
    if MODELS[name].get(key) != RELEASE_SHA:
        raise ValueError('Retired checkpoint or mask: {} is not from the official ZipDepth release. '
                         'Install the release-derived bundle.'.format(name))


def sha256(path):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def board_name():
    for path in ('/proc/device-tree/model', '/sys/firmware/devicetree/base/model'):
        if Path(path).is_file():
            return Path(path).read_bytes().rstrip(b'\0\n').decode()
    return ''


def is_nano(board):
    return 'jetson' in board.lower() and 'nano' in board.lower()


def command_line():
    argv = getattr(sys, 'orig_argv', None)
    if argv is None:
        # JetPack 4's Python 3.6 omits interpreter flags from sys.argv.
        proc = Path('/proc/self/cmdline')
        argv = ([os.fsdecode(arg) for arg in proc.read_bytes().split(b'\0')[:-1]]
                if proc.is_file() else [sys.executable] + sys.argv)
    return ' '.join(shlex.quote(arg) for arg in argv)


def build(name):
    spec = MODELS[name]
    MODEL_CONFIGS[name] = dict(MODEL_CONFIGS['base'], dims=[48, 96, spec['s3'], spec['s4']])
    model = ZipDepth(name).eval()
    model.encoder.fuse()
    if sum(t.numel() for t in model.parameters()) != spec['params']:
        raise ValueError('architecture size mismatch: ' + name)
    return model


def weights_path(name):
    return HERE / 'models' / (name + '.npz')


def load_model(name, device, weights=None, runtime='table6'):
    require_release(name)
    if runtime not in RUNTIMES:
        raise ValueError('unknown runtime: {}'.format(runtime))
    path = weights_path(name) if weights is None else weights
    if weights is None and sha256(path) != MODELS[name]['package_sha256']:
        raise ValueError('packaged weight SHA256 mismatch: {}'.format(path))
    model = build(name)
    with np.load(str(path), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    # Match the ZipDepth benchmark's remaining consecutive Conv2d/BatchNorm2d pairs.
    for seq in list(model.modules()):
        if isinstance(seq, nn.Sequential):
            entries = list(seq.named_children())
            for (ck, conv), (bk, bn) in zip(entries, entries[1:]):
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    setattr(seq, ck, fuse_conv_bn_eval(conv, bn))
                    delattr(seq, bk)
    if runtime == 'nano':
        from nano_runtime import optimize_for_nano
        optimize_for_nano(model)
    return model.to(device).eval()


@inference_mode()
def measure(model, x, warmup, runs):
    gpu = x.is_cuda
    for _ in range(warmup):
        model(x)
        if gpu:
            torch.cuda.synchronize()
    if gpu:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        if gpu:
            start.record()
            y = model(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t = time.perf_counter()
            y = model(x)
            times.append((time.perf_counter() - t) * 1000)
    depth = y[0, 0].cpu().numpy()
    if depth.shape != (SIZE, SIZE) or not np.isfinite(depth).all():
        raise ValueError('invalid depth prediction')
    if not np.isfinite(times).all() or min(times) <= 0:
        raise RuntimeError('invalid forward timing')
    return depth, times


@inference_mode()
def stage_timings(model, x, runs):
    e, d = model.encoder, model.decoder
    spans = [('stem_S1_S2', e.stem_half, e.stage2), ('S3_S4', e.down3, e.stage4),
             ('SPPF_cross_scale', e.spp, e.cross_scale), ('decoder_fusions', d.proj4, d.fuse_half),
             ('depth_head', d.head_half, d.convex_up)]
    handles, marks, samples = [], {}, {name: [] for name, _, _ in spans}

    def hook(key):
        if x.is_cuda:
            event = torch.cuda.Event(enable_timing=True)
            marks[key] = event
            def stamp(*args):
                event.record()
        else:
            def stamp(*args):
                marks[key] = time.perf_counter()
        return stamp

    try:
        for name, first, last in spans:
            handles.append(first.register_forward_pre_hook(hook((name, 0))))
            handles.append(last.register_forward_hook(hook((name, 1))))
        for _ in range(runs):
            model(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            for name in samples:
                a, b = marks[name, 0], marks[name, 1]
                samples[name].append(a.elapsed_time(b) if x.is_cuda else (b-a)*1000)
    finally:
        for handle in handles:
            handle.remove()
    if any(not np.isfinite(v).all() or min(v) <= 0 for v in samples.values()):
        raise RuntimeError('invalid stage timing')
    return {name:float(np.median(v)) for name,v in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=NAMES + ('all',), default=DEFAULT)
    parser.add_argument('--image', type=Path, default=HERE / 'example.jpg')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--require-jetson', action='store_true', help='require a Jetson Nano/Orin Nano device tree')
    parser.add_argument('--runtime', choices=RUNTIMES, default='table6', help='reference or Nano FP32 graph')
    parser.add_argument('--cudnn-search', action='store_true', help='search fixed-shape CUDA kernels during warm-up (uses extra workspace)')
    parser.add_argument('--breakdown', action='store_true', help='time five network stages separately after the main measurement')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--runs', type=int, default=200)
    parser.add_argument('--weights', type=Path, help='optional cut NPZ for the selected architecture')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    board = board_name()
    if args.require_jetson and not is_nano(board):
        parser.error('Jetson Nano/Orin Nano not identified in device tree: {!r}'.format(board))
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; install the NVIDIA PyTorch build for your JetPack or explicitly use --device cpu')
    if args.warmup < 0 or args.runs < 1 or (args.weights and args.model == 'all'):
        parser.error('require warmup >= 0, runs >= 1 and one architecture per --weights override')
    if args.cudnn_search and (args.device != 'cuda' or not args.warmup or not torch.backends.cudnn.is_available()
                              or not torch.backends.cudnn.enabled):
        parser.error('--cudnn-search requires enabled cuDNN, CUDA and at least one warm-up')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = args.cudnn_search
    img = cv2.imread(str(args.image))
    if img is None:
        parser.error('cannot read image: {}'.format(args.image))
    rgb = cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(args.device).float()/255
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('choose an empty --out directory to preserve previous evidence: {}'.format(out))
    jetson = is_nano(board)
    log_path = out / ('jetson_run_log.txt' if jetson else 'host_run_log.txt')
    device = torch.cuda.get_device_name(x.device) if x.is_cuda else platform.machine()
    rows, predictions = [], []
    with log_path.open('x') as log:
        def emit(line):
            print(line, flush=True)
            print(line, file=log, flush=True)
        emit('$ ' + command_line())
        emit('cwd={}  board={}  inference_device={}  device={} ({})'.format(
            Path.cwd(), board or 'non-Jetson/unidentified', 'GPU' if x.is_cuda else 'CPU', x.device, device))
        emit('torch={}  cuda={}  cudnn={}  python={}'.format(torch.__version__, torch.version.cuda,
                                                             torch.backends.cudnn.version(), platform.python_version()))
        emit('Benchmark autograd guard={}'.format(inference_mode.__name__))
        emit('Image={}  input=1x3x384x384  PyTorch fused FP32 / NCHW / TF32 off  runtime={}  cuDNN search={}'.format(
            args.image.resolve(), args.runtime, args.cudnn_search))
        emit('Warm-up={}  measured={}  forward only; no outlier filtering; FPS=1000/p50_ms'.format(args.warmup,args.runs))
        for name in (NAMES if args.model == 'all' else (args.model,)):
            weights = args.weights or weights_path(name)
            path = weights.resolve()
            emit('Model={}  model_filename={}  weights={}  sha256={}'.format(name, weights.name, path, sha256(path)))
            model = load_model(name, args.device, args.weights, args.runtime)
            depth, times = measure(model, x, args.warmup, args.runs)
            detail = {}
            if args.breakdown:
                n = 20
                stages = stage_timings(model, x, n)
                detail = dict(stage_runs=n, stage_median_ms=stages)
                emit('Diagnostic stage medians (ms, separate {} forwards): {}'.format(n, json.dumps(stages)))
            del model
            np.save(str(out / (name+'.npy')), depth)
            gray = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            png = out / (name+'.png')
            if not cv2.imwrite(str(png), cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)):
                raise IOError('cannot save depth map: {}'.format(png))
            predictions.append(png)
            median = float(np.median(times))
            row = dict(model=name, weights=path.name, device=device, backend=args.device, board=board,
                       runtime=args.runtime, cudnn_search=args.cudnn_search, s3=MODELS[name]['s3'], s4=MODELS[name]['s4'],
                       params=MODELS[name]['params'], width=SIZE, height=SIZE, batch=1, precision='fused FP32',
                       warmup=args.warmup, runs=args.runs, median_ms=median, fps=1000/median,
                       mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)))
            rows.append(row)
            (out / (name+'.json')).write_text(json.dumps(dict(row, samples_ms=times, **detail), indent=2, allow_nan=False))
            emit('Prediction=relative inverse depth [384,384] min={:.6f} max={:.6f}'.format(depth.min(), depth.max()))
            emit('median={:.4f} ms  FPS={:.2f}  p95={:.4f} ms  PNG={}  raw={}'.format(
                median, row['fps'], row['p95_ms'], png, out / (name+'.npy')))
        with (out / 'benchmark.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        emit('Results={}  Log={}'.format(out / 'benchmark.csv', log_path))
        if jetson:
            emit('Submit together (log + predicted depth maps): ' +
                 ', '.join(path.name for path in [log_path] + predictions))
    if jetson:
        archive = out / 'jetson_submission.zip'
        pending = archive.with_suffix('.zip.tmp')
        with ZipFile(str(pending), 'x') as bundle:
            for path in [log_path] + predictions:
                bundle.write(str(path), arcname=path.name)
        pending.replace(archive)
        print('Submission archive: {}'.format(archive), flush=True)


if __name__ == '__main__':
    main()
