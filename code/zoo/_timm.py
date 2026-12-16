"""Pengganti beberapa fungsi timm."""
import glob, os, types
import torch
import torch.nn as nn


def to_2tuple(x):
    return tuple(x) if isinstance(x, (list, tuple)) else (x, x)


def drop_path(x, drop_prob=0., training=False, scale_by_keep=True):
    if drop_prob == 0. or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    r = x.new_empty(shape).bernoulli_(keep)
    if keep > 0.0 and scale_by_keep:
        r.div_(keep)
    return x * r


class DropPath(nn.Module):
    def __init__(self, drop_prob=0., scale_by_keep=True):
        super().__init__()
        self.drop_prob, self.scale_by_keep = drop_prob, scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return nn.init.trunc_normal_(tensor, mean, std, a, b)


def trunc_normal_tf_(tensor, mean=0., std=1., a=-2., b=2.):
    with torch.no_grad():
        nn.init.trunc_normal_(tensor, 0, 1.0, a, b)
        tensor.mul_(std).add_(mean)
    return tensor


def named_apply(fn, module, name="", depth_first=True, include_root=False):
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def register_model(fn):
    return fn


weight_init = types.SimpleNamespace(trunc_normal_=trunc_normal_)

MBV3_FILE = "mobilenet_v3_large-8738ca79.pth"


def mobilenet_v3_large_imagenet():
    """MobileNetV3-Large berbobot ImageNet (identik dengan torchvision pretrained=True)"""
    from torchvision import models
    net = models.mobilenet_v3_large()
    roots = [os.environ.get("ZOO_WEIGHTS", ""), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights"),
             os.environ.get("KAGGLE_IN", "/kaggle/input")]
    for r in roots:
        if r and os.path.isdir(r):
            hit = glob.glob(os.path.join(r, "**", MBV3_FILE), recursive=True)
            if hit:
                net.load_state_dict(torch.load(hit[0], map_location="cpu"))
                return net
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
    return models.mobilenet_v3_large(weights=w)
