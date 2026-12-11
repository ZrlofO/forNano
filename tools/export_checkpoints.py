"""Workstation only: package the released Base and four frozen SpatialDist+KD students."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zipdepth_arch import MODEL_CONFIGS, ZipDepth

SOURCES = (
    ('base', 192, 384, 6143710, 'a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65'),
    ('4.5M', 168, 316, 4516210, 'd098961712f6b0285d0d885e04c9c0218f9eaa28facb5c671b6f2d493052ae64'),
    ('3.4M', 144, 272, 3440930, '08cb0e51478c32ad9dafb807e9cb53884d1b61fe475dc1c5228e18cb8b9af6df'),
    ('2.5M', 120, 224, 2482784, '8652a2812927304e0e00dbcae3177650f08b723bc8bc64a07cb1803311ac0207'),
    ('1.5M', 96, 148, 1489912, '795e6cdd1b7f50088bc7157fb23ab5c58f97d7cd062817e3a89a4859ecc8ea3b'),
)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    root = parser.parse_args().project
    records, masks = {}, {}
    for budget, s3, s4, params, expected in SOURCES:
        base = budget == 'base'
        name = 'base' if base else 'spatialdist_' + budget
        path = (root/'vendor/ZipDepth/checkpoints/zipdepth_base.pth' if base else
                root/'run_decoder_distribution_kd'/budget/'SpatialDist_final.pt')
        if digest(path) != expected:
            raise ValueError(f'Unexpected checkpoint: {path}')
        raw = torch.load(path, weights_only=True, map_location='cpu')
        MODEL_CONFIGS[name] = dict(MODEL_CONFIGS['base'], dims=[48,96,s3,s4])
        net = ZipDepth(name).eval()
        if base:
            net.load_state_dict(raw, strict=True)
        net.encoder.fuse()
        if not base:
            if (raw['arm'], raw['update'], raw['layout']['s3'], raw['layout']['s4']) != ('SpatialDist',5000,s3,s4):
                raise ValueError(f'Wrong model or stage: {path}')
            net.load_state_dict(raw['model'], strict=True)
            directory = root/'run_decoder_distribution_cut'
            if budget != '3.4M':
                directory = directory/'budgets'/budget
            cut = directory/'SpatialDist_cut.pt'
            if digest(cut) != raw['cut_sha']:
                raise ValueError(f'Wrong source cut: {cut}')
            mask = json.loads((directory/'SpatialDist_mask.json').read_text())['mask']
            masks[name] = {k:mask[k] for k in ('s3','s4','se','gc','spp')}
        if sum(t.numel() for t in net.parameters()) != params:
            raise ValueError(f'Wrong deployment size: {name}')
        out = ROOT/'models'/(name+'.npz')
        np.savez(str(out), **{k:t.detach().cpu().numpy() for k,t in net.state_dict().items()})
        records[name] = dict(s3=s3,s4=s4,params=params,source=str(path.relative_to(root)),
                             source_sha256=expected,package_sha256=digest(out))
    (ROOT/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    (ROOT/'tools/channel_masks.json').write_text(json.dumps(masks,separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
