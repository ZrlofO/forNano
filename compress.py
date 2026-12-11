"""Apply the frozen S3/S4 SpatialDist selections to a fused Base; no KD in this step."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import HERE, MODELS, NAMES, build, require_release, sha256, weights_path


def cut_state(parent, masks, name):
    roles = {
        'encoder.down3.fused_conv': (None,'s3'), 'encoder.down4.fused_conv': ('s3','s4'),
        'encoder.stage3.6.fc.0': ('s3','se'), 'encoder.stage3.6.fc.2': ('se','s3'),
        'encoder.stage3.7.context_weight': ('s3',None), 'encoder.stage3.7.transform.0': ('s3','gc'),
        'encoder.stage3.7.transform.3': ('gc','s3'), 'encoder.spp.cv1.conv': ('s4','spp'),
        'encoder.spp.cv2.conv': ('cat','s4'), 'encoder.cross_scale.low_to_high': ('s4','s3'),
        'encoder.cross_scale.high_to_low': ('s3','s4'), 'decoder.proj4.conv': ('s4',None),
        'decoder.fuse3.proj_high': ('s3',None)}
    for stage, count in ((3,6),(4,2)):
        for i in range(count):
            roles['encoder.stage{}.{}.fused_conv'.format(stage,i)] = ('s'+str(stage),)*2
    bns = {'encoder.stage3.7.transform.1':'gc', 'encoder.spp.cv1.bn':'spp', 'encoder.spp.cv2.bn':'s4'}
    modules = dict(parent.named_modules())
    masks = dict(masks, cat=[j*parent.encoder.spp.cv1.conv.out_channels+i for j in range(4) for i in masks['spp']])
    out = {}
    for key, t in parent.state_dict().items():
        layer, _, field = key.rpartition('.')
        if layer in roles:
            cin, cout = roles[layer]
            conv = modules[layer]
            ins, outs = masks.get(cin,range(conv.in_channels)), masks.get(cout,range(conv.out_channels))
            if field == 'bias':
                t = t[list(outs)]
            else:
                iw, ow = conv.in_channels//conv.groups, conv.out_channels//conv.groups
                t = torch.cat([t[[i for i in outs if i//ow==g]][:,[i%iw for i in ins if i//iw==g]]
                               for g in range(conv.groups)])
        elif layer in bns and t.dim():
            t = t[masks[bns[layer]]]
        out[key] = t
    build(name).load_state_dict(out, strict=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=[n for n in NAMES if n!='base'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require_release(args.model)
    require_release('base')
    if sha256(weights_path('base')) != MODELS['base']['package_sha256']:
        raise ValueError('Official Base package SHA256 mismatch')
    if args.out.suffix != '.npz' or args.out.exists() or args.out.resolve().parent == (HERE/'models').resolve():
        parser.error('use a new .npz outside models/; packaged KD weights must not be overwritten')
    parent = build('base')
    with np.load(str(weights_path('base')), allow_pickle=False) as data:
        parent.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files}, strict=True)
    masks = json.loads((HERE/'tools/channel_masks.json').read_text())[args.model]
    weights = cut_state(parent,masks,args.model)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(str(args.out), **{k:v.numpy() for k,v in weights.items()})
    print('Physically pruned official Base (no KD): {}'.format(args.out))


if __name__ == '__main__':
    main()
