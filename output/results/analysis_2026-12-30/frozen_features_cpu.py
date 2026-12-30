"""Frozen photo features of a dataset's validation images, on the CPU: python frozen_features_cpu.py DATASET (from the project root).

DINOv2 and ConvNeXt as in encoder_features.py and second_model_features.py; SigLIP 2 comes from its
untrained run. First checks 16 Corel-10K photos against the stored features. Writes
output/embeddings/frozen_validation/DATASET.npz, which go_check.py reads.
"""

import os
import sys
import time

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel

sys.path[:0] = [os.getcwd(), os.path.dirname(__file__)]
from load_timm import load  # noqa: E402
from vlm_cbir import data  # noqa: E402

D = sys.argv[1]
OUT = "output/embeddings/frozen_validation/"
torch.set_num_threads(6)


def features(model, mean, std, dataset, first=None):
    items = data.load_items(dataset)
    val = data.load_split(dataset, items)["val"][:first]
    images = data.load_images(dataset, items.paths)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).float() for v in (mean, std))
    rows = []
    with torch.inference_mode():
        for i in range(0, len(val), 16):
            x = model((torch.from_numpy(np.stack([images[j] for j in val[i:i + 16]])).float() / 255 - mean) / std)
            rows.append(x if torch.is_tensor(x) else x.pooler_output)
    return torch.cat(rows).numpy()


def models():
    repo, rev = "facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
    c = AutoImageProcessor.from_pretrained(repo, revision=rev)
    yield "dinov2", "encoders", AutoModel.from_pretrained(repo, revision=rev, dtype=torch.float32).eval(), c.image_mean, c.image_std
    m = load("convnext_base.fb_in22k_ft_in1k").float().eval()
    yield "convnext_base", "second", m, m.pretrained_cfg["mean"], m.pretrained_cfg["std"]


items = data.load_items(D)
val = data.load_split(D, items)["val"]
run = np.load(f"output/embeddings/{D}/zeroshot_siglip2_seed0.npz")
out = {f"{D}|siglip2": run["img"][val], f"{D}|siglip2_text": run["txt"][val]}
for name, file, model, mean, std in models():
    start = time.time()
    a, b = features(model, mean, std, "Corel-10K", 16), np.load(f"{OUT}{file}.npz")[f"Corel-10K|{name}"][:16]
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print(name, "agreement with the stored Corel features, lowest cosine", cos.min(), flush=True)
    assert cos.min() > 0.999
    out[f"{D}|{name}"] = features(model, mean, std, D)
    assert np.isfinite(out[f"{D}|{name}"]).all() and len(out[f"{D}|{name}"]) == len(val)
    print(name, out[f"{D}|{name}"].shape, round(time.time() - start), "s", flush=True)
np.savez(f"{OUT}{D}.npz", **out)
