"""Stream video through SuperDepth and save a silent relative inverse-depth MP4."""
import argparse
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch

from run import DEFAULT, NAMES, RUNTIMES, load_model

W, H = 384, 288
VIDEO_MODELS = NAMES


def frame_rate(source, input_options=()):
    info = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=avg_frame_rate,r_frame_rate', '-of', 'json', *input_options, '-i', source])
    streams = json.loads(info.decode())['streams']
    if not streams:
        raise ValueError('input contains no video stream')
    for key in ('avg_frame_rate', 'r_frame_rate'):
        rate = streams[0].get(key)
        if rate and rate != '0/0' and Fraction(rate) > 0:
            return rate
    raise ValueError('input has no usable frame rate')


@torch.no_grad()
def convert(source, output, device, compare=False, model_name=DEFAULT, runtime='table6'):
    input_options = []
    if compare:
        if device != 'cuda':
            raise ValueError('comparison requires CUDA')
        # Uploaded files must be self-contained media, not playlists or URLs.
        demuxer = {'.mp4': 'mov', '.mov': 'mov', '.mkv': 'matroska'}[Path(source).suffix.lower()]
        input_options = ['-protocol_whitelist', 'file', '-f', demuxer]
    fps = frame_rate(source, input_options)
    model = load_model(model_name, device, runtime=runtime)
    ffmpeg = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror']
    decode = ffmpeg + input_options + ['-i', source, '-map', '0:v:0', '-vf', 'scale=384:288',
                       '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    timings = []
    if compare:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    with tempfile.TemporaryDirectory(dir=str(output.parent)) as tmp:
        movie = Path(tmp)/'depth.mp4'
        size = '768x288' if compare else '384x288'
        codec = (['-c:v', 'libx264', '-preset', 'ultrafast', '-movflags', '+faststart']
                 if compare else ['-c:v', 'mpeg4', '-q:v', '3'])
        encode = ffmpeg + ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', size,
                           '-r', fps, '-i', 'pipe:0'] + codec + ['-pix_fmt', 'yuv420p', str(movie)]
        with subprocess.Popen(decode, stdout=subprocess.PIPE) as reader:
            try:
                with subprocess.Popen(encode, stdin=subprocess.PIPE) as writer:
                    try:
                        while True:
                            frame = reader.stdout.read(W*H*3)
                            if not frame:
                                break
                            if len(frame) != W*H*3:
                                raise IOError('truncated RGB frame')
                            rgb = np.frombuffer(frame, np.uint8).reshape(H, W, 3)
                            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy())
                            x = x.unsqueeze(0).to(device).float()/255
                            if compare:
                                if not count:
                                    for _ in range(5):
                                        model(x)
                                    torch.cuda.synchronize()
                                start.record()
                            pred = model(x)
                            if compare:
                                end.record()
                                end.synchronize()
                                timings.append(start.elapsed_time(end))
                            depth = pred[0, 0].cpu().numpy()
                            if depth.shape != (H, W) or not np.isfinite(depth).all():
                                raise ValueError('invalid depth at frame {}'.format(count))
                            gray = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX,
                                                 dtype=cv2.CV_8U)
                            color = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS),
                                                 cv2.COLOR_BGR2RGB)
                            pixels = np.concatenate((rgb, color), axis=1) if compare else color
                            writer.stdin.write(pixels.tobytes())
                            count += 1
                    finally:
                        writer.stdin.close()
                if reader.wait() or writer.returncode or not count:
                    raise IOError('video conversion failed (decode={}, encode={}, frames={})'
                                  .format(reader.returncode, writer.returncode, count))
            finally:
                reader.stdout.close()
                if reader.poll() is None:
                    reader.terminate()
        movie.replace(output)
    print('Saved {} frames at {} fps: {}'.format(count, fps, output))
    if compare:
        total_ms = sum(timings)
        if total_ms <= 0:
            raise RuntimeError('invalid CUDA event timing')
        return dict(frames=count, fps=1000*count/total_ms, mean_ms=total_ms/count,
                    p95_ms=float(np.percentile(timings, 95)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='direct video URL or local video file')
    parser.add_argument('--model', choices=VIDEO_MODELS, default=DEFAULT)
    parser.add_argument('-o', '--output', type=Path, default=Path('superdepth.mp4'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--runtime', choices=RUNTIMES, default='table6')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable: install the NVIDIA PyTorch wheel matching JetPack')
    if args.output.suffix.lower() != '.mp4' or args.output.exists():
        parser.error('choose a new .mp4 output path')
    convert(args.source, args.output, args.device, model_name=args.model, runtime=args.runtime)
