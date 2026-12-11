"""Inference-only FP32 graph rewrites for the five frozen ZipDepth variants."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from zipdepth_arch import ConvBN, MinimalCrossScale, MinimalMultiScale, UltraLightFusion


class ProjectFirstFusion(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.high = fuse_conv_bn_eval(src.proj_high, src.bn)
        self.low = src.proj_low
        # BN(a+b) = (scale*a + offset) + scale*b; apply the offset only once.
        scale = src.bn.weight * torch.rsqrt(src.bn.running_var + src.bn.eps)
        self.low.weight.mul_(scale[:, None, None, None])
        if self.low.bias is not None:
            self.low.bias.mul_(scale)

    def forward(self, high, low):
        low = F.interpolate(self.low(low), size=high.shape[-2:], mode='bilinear', align_corners=False)
        return self.high(high).add_(low).relu_()


class PoolFirstCrossScale(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.low_to_high = src.low_to_high
        self.high_to_low = src.high_to_low

    def forward(self, high, low):
        down = self.high_to_low(F.adaptive_avg_pool2d(high, low.shape[-2:]))
        up = F.interpolate(self.low_to_high(low), size=high.shape[-2:], mode='nearest')
        return torch.add(high, up, alpha=.3), torch.add(low, down, alpha=.3)


def fuse_multiscale(src):
    channels = src.bn.num_features
    conv = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
    # Place both dilations in one kernel, fold BN, then add the residual identity.
    conv.weight.zero_()
    conv.weight[:, :, 1:4, 1:4].add_(src.branch1.weight)
    conv.weight[:, :, ::2, ::2].add_(src.branch2.weight)
    scale = src.bn.weight * torch.rsqrt(src.bn.running_var + src.bn.eps)
    conv.weight.mul_(scale[:, None, None, None])
    conv.weight[:, 0, 2, 2].add_(1)
    conv.bias.copy_(src.bn.bias - src.bn.running_mean * scale)
    return conv


@torch.no_grad()
def optimize_for_nano(parent):
    """Rewrite a strictly loaded CPU eval graph, before moving it onto the Nano."""
    for name, child in list(parent.named_children()):
        if isinstance(child, ConvBN):
            child.conv = fuse_conv_bn_eval(child.conv, child.bn)
            child.bn = nn.Identity()
        elif isinstance(child, UltraLightFusion):
            setattr(parent, name, ProjectFirstFusion(child))
        elif isinstance(child, MinimalMultiScale):
            setattr(parent, name, fuse_multiscale(child))
        elif isinstance(child, MinimalCrossScale):
            setattr(parent, name, PoolFirstCrossScale(child))
        else:
            optimize_for_nano(child)
