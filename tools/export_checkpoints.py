"""Workstation only: package the released Base and four frozen SpatialDist+KD students."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from zipdepth_arch import MODEL_CONFIGS, ZipDepth

from run import RELEASE_SHA
from compress import cut_state

SOURCES = (('base', 192, 384, 6143710), ('4.5M', 168, 316, 4516210), ('3.4M', 144, 272, 3440930),
           ('2.5M', 120, 224, 2482784), ('1.5M', 96, 148, 1489912))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def export(root, temp):
    results = root/'run_zipdepth_release'
    protocol = json.loads((results/'protocol.json').read_text())
    if protocol['parent'] != RELEASE_SHA:
        raise ValueError(f'Wrong experiment parent: {results}')
    records, masks = {}, {}
    for budget, s3, s4, params in SOURCES:
        base = budget == 'base'
        name = 'base' if base else 'spatialdist_' + budget
        path = (root/'vendor/ZipDepth/checkpoints/zipdepth_base.pth' if base else
                results/budget/'SpatialDist_final.pt')
        expected = RELEASE_SHA
        if not base:
            evaluation = results/'evaluation/nyuv2_official'/f'SpatialDist_{budget}_5000/protocol.json'
            verified = json.loads(evaluation.read_text())
            if verified['parent_sha'] != RELEASE_SHA or verified['order_sha'] != protocol['order_sha']:
                raise ValueError(f'Wrong evaluated parent or KD stream: {evaluation}')
            expected = verified['checkpoint_sha']
        if digest(path) != expected:
            raise ValueError(f'Unexpected checkpoint: {path}')
        raw = torch.load(path, weights_only=True, map_location='cpu')
        MODEL_CONFIGS[name] = dict(MODEL_CONFIGS['base'], dims=[48,96,s3,s4])
        net = ZipDepth(name).eval()
        if base:
            net.load_state_dict(raw, strict=True)
        net.encoder.fuse()
        if base:
            parent = net
        else:
            if (raw['arm'], raw['update'], raw['layout']['s3'], raw['layout']['s4']) != ('SpatialDist',5000,s3,s4):
                raise ValueError(f'Wrong model or stage: {path}')
            net.load_state_dict(raw['model'], strict=True)
            directory = results/budget
            cut = directory/'SpatialDist_cut.pt'
            cut_ck = torch.load(cut,weights_only=True,map_location='cpu')
            if (digest(cut) != raw['cut_sha'] or raw['parent_sha'] != RELEASE_SHA
                    or raw['order_sha'] != protocol['order_sha']
                    or cut_ck['parent_sha'] != RELEASE_SHA):
                raise ValueError(f'Wrong source cut: {cut}')
            mask = json.loads((directory/'SpatialDist_mask.json').read_text())['mask']
            masks[name] = {k:mask[k] for k in ('s3','s4','se','gc','spp')}
            sliced = cut_state(parent, masks[name], name)
            for k, v in cut_ck['model'].items():
                torch.testing.assert_close(sliced[k], v, atol=0, rtol=0)
        if sum(t.numel() for t in net.parameters()) != params:
            raise ValueError(f'Wrong deployment size: {name}')
        out = temp/(name+'.npz')
        np.savez(str(out), **{k:t.detach().cpu().numpy() for k,t in net.state_dict().items()})
        records[name] = dict(s3=s3,s4=s4,params=params,source=str(path.relative_to(root)),
                             source_sha256=expected,parent_sha256=RELEASE_SHA,package_sha256=digest(out))
    for name in records:
        (temp/(name+'.npz')).replace(ROOT/'models'/(name+'.npz'))
    (temp/'masks.json').write_text(json.dumps(masks,separators=(',',':'))+'\n')
    (temp/'masks.json').replace(ROOT/'tools/channel_masks.json')
    (temp/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    (temp/'manifest.json').replace(ROOT/'manifest.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    root = parser.parse_args().project
    with TemporaryDirectory(dir=ROOT) as temp:
        export(root, Path(temp))


if __name__ == '__main__':
    main()
