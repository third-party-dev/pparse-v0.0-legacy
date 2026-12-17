"""Tensor shapes of the models behind the ISO/IEC 15938-18 edition 2 incremental streams, as JSON.

Those streams leave the dimensions out; the test model takes them from the original model. The changes to the
stock torchvision models follow NCTM-2.0 framework/mpeg_applications/utils/transforms.py. Needs torchvision.
"""
import json

import torchvision.models as tv
from torch import nn


def uc14a():
    model = tv.vgg16()
    model.avgpool = nn.Sequential(nn.BatchNorm2d(512))
    model.classifier = nn.Sequential(nn.Linear(512 * 4 * 4, 256), nn.ReLU(True), nn.Linear(256, 2))
    return model


def uc10(name):
    model = getattr(tv, name)()
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, 20)
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, 20)
    return model


models = {"UC14A_vgg16": uc14a(), **{f"UC10_{n}": uc10(n) for n in ("resnet18", "vgg11", "mobilenet_v2")}}
print(json.dumps({k: {n: list(t.shape) for n, t in m.state_dict().items() if t.dim()} for k, m in models.items()}))
