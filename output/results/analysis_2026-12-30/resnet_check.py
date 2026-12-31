"""ResNet-50 as the classic photo-only baseline: python resnet_check.py DATASET (from the project root, CPU only).

Requested by the user on 2026-12-31. Frozen, ImageNet-1k weights V1 of torchvision, pooled 2,048
values, the same cached 224 px photos as every other model. Validation images only, seed 0. The
other systems, the way of adding captions and the intervals are those of go_check.py. This baseline
is reported next to ConvNeXt, not instead of it: ConvNeXt was scored before and is stronger.
"""

import contextlib
import io
import os
import sys

import numpy as np
import torch
import torchvision

D = sys.argv[1]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its report is stored elsewhere
    sys.argv = ["go_check.py", D] + (["qwen"] if D == "Corel-10K" else [])
    import go_check as g
from vlm_cbir import data  # noqa: E402

torch.set_num_threads(4)
file = f"output/embeddings/frozen_validation/resnet50_{D}.npy"
if not os.path.exists(file):
    model = torchvision.models.resnet50(weights=None)
    model.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth"), weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    images = data.load_images(D, g.items.paths)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    with torch.inference_mode():
        rows = [model((torch.from_numpy(np.stack([images[j] for j in g.val[i:i + 16]])).float() / 255 - mean) / std)
                for i in range(0, g.n, 16)]
    np.save(file, torch.cat(rows).numpy())
x = np.load(file)
assert x.shape == (g.n, 2048) and np.isfinite(x).all()
res = g.ap(g.sim(x))
print(f"{D}, validation, mAP. ResNet-50 frozen, photos only: {100 * res.mean():.1f}")
for k, v in g.one.items():
    print(f"{k}, photos only: {100 * v.mean():.1f}, minus ResNet-50 {g.gain(v, res)}")
for (p, t), s in g.both.items():
    if t.split()[0] == p.split()[0] and "two-stage" in t:
        print(f"{p} + {t} captions: {100 * s.mean():.1f}, minus ResNet-50 {g.gain(s, res)}")
