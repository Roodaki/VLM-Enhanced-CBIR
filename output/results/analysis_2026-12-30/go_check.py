"""Apply the preset rules to the trained models: python go_check.py DATASET [qwen] (from the project root).

Validation images only, seed 0. Similarity matrices are standardised, then added; weights are
cross-fitted (chosen on four fifths of the queries, scored on the rest). Intervals resample
classes, then queries. Written and committed before any trained ConvNeXt or SigLIP 2 result.
Captions must add at least 1 point to the best photo-only system, single or pair, with the
interval above zero. Test images are never read. "qwen": two-stage and joint runs with the new captions.
"""

import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from vlm_cbir import data  # noqa: E402
from vlm_cbir.report import bootstrap  # noqa: E402

D = sys.argv[1]
C = "".join("_" + a for a in sys.argv[2:3])
torch.set_num_threads(4)
items = data.load_items(D)
val = data.load_split(D, items)["val"]
y = items.labels[val]
Y, n = torch.tensor(y), len(val)
off = ~torch.eye(n, dtype=bool)
rank = torch.arange(1, n)
fold = np.random.default_rng(0).permutation(n) % 5


def sim(x):
    x = torch.tensor(np.asarray(x, dtype=np.float32))
    x = x / x.norm(dim=1, keepdim=True)
    s = x @ x.T
    return (s - s[off].mean()) / s[off].std()


def ap(s):
    s = s.clone()
    s.fill_diagonal_(-1e9)
    hit = (Y[s.argsort(1, descending=True)[:, :-1]] == Y[:, None]).float()
    return ((hit * hit.cumsum(1) / rank).sum(1) / hit.sum(1)).numpy()


def mix(*m):
    """Per-query scores of the weighted sum, with cross-fitted weights, and the overall best weights."""
    grid = np.arange(0, 1.001, 0.1)
    ws = [(1 - w, w) for w in grid] if len(m) == 2 else [(1 - a - b, a, b) for a in grid for b in grid if a + b < 0.901]
    table = np.stack([ap(sum(w * x for w, x in zip(c, m))) for c in ws])
    out = np.empty(n)
    for f in range(5):
        out[fold == f] = table[table[:, fold != f].mean(1).argmax(), fold == f]
    return out, tuple(round(float(w), 1) for w in ws[table.mean(1).argmax()])


def gain(a, b):
    d = (a - b).astype(float)
    lo, hi = bootstrap(d, y, 2000)
    return f"{100 * d.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def run(name, part):
    file = f"output/embeddings/{D}/{name}_seed0.npz"
    done = os.path.exists(f"output/results/v2_clean_split/{D}/{name}_seed0.json")
    return sim(np.load(file)[part][val]) if done and os.path.exists(file) else None


frozen = {**np.load("output/embeddings/frozen_validation/second.npz"), **np.load("output/embeddings/frozen_validation/encoders.npz")}
if os.path.exists(f"output/embeddings/frozen_validation/{D}.npz"):  # written by frozen_features_cpu.py
    frozen.update(np.load(f"output/embeddings/frozen_validation/{D}.npz"))
photos = {
    "CLIP frozen": run("zeroshot", "img"),
    "CLIP trained": run("classid", "img"),
    "SigLIP2 frozen": sim(frozen[f"{D}|siglip2"]),
    "SigLIP2 trained": run("classid_siglip2", "img"),
    "SigLIP2 joint": run("joint_siglip2" + C, "img"),
    "DINOv2 frozen": sim(frozen[f"{D}|dinov2"]),
    "ConvNeXt frozen": sim(frozen[f"{D}|convnext_base"]),
    "ConvNeXt trained": run("classid_convnext", "img"),
}
captions = {
    "CLIP untrained": run("zeroshot" + C, "txt"),
    "CLIP two-stage": run("twostage" + C, "txt"),
    "SigLIP2 untrained": None if C else sim(frozen[f"{D}|siglip2_text"]),
    "SigLIP2 two-stage": run("twostage_siglip2" + C, "txt"),
    "SigLIP2 joint": run("joint_siglip2" + C, "txt"),
    "ConvNeXt two-stage": run("twostage_convnext" + C, "txt"),
}
print(D, "not available yet:", [k for d in (photos, captions) for k, v in d.items() if v is None] or "nothing")
photos, captions = ({k: v for k, v in d.items() if v is not None} for d in (photos, captions))
one, text = {k: ap(v) for k, v in photos.items()}, {k: ap(v) for k, v in captions.items()}
print("photos only:", {k: round(100 * float(v.mean()), 1) for k, v in one.items()})
print("captions only:", {k: round(100 * float(v.mean()), 1) for k, v in text.items()}, flush=True)

print("\n1. Training against frozen, photos only")
for m in ("CLIP", "SigLIP2", "ConvNeXt"):
    if f"{m} trained" in one:
        print(f"{m}: {gain(one[f'{m} trained'], one[f'{m} frozen'])}")

print("\n2. Captions added to each trained model, against the same model with photos only")
both = {}
for p in (k for k in photos if "frozen" not in k):
    own = "SigLIP2 joint" if "joint" in p else p.replace("trained", "two-stage")
    for t in dict.fromkeys((own, "CLIP untrained", "SigLIP2 untrained")):
        if t in captions:
            both[p, t], w = mix(photos[p], captions[t])
            print(f"{p} + {t}: {100 * both[p, t].mean():.1f} {w} adds {gain(both[p, t], one[p])}", flush=True)

print("\n3. Multimodal against the photo-only rival")
if "ConvNeXt trained" in one:
    for (p, t), s in both.items():
        if "ConvNeXt" not in p:
            print(f"{p} + {t} minus ConvNeXt trained, photos only: {gain(s, one['ConvNeXt trained'])}")

print("\n4. Captions added to the best photo-only system")
pairs = {c: mix(photos[c[0]], photos[c[1]]) for c in itertools.combinations([k for k in photos if "joint" not in k], 2)}
for c, (s, w) in sorted(pairs.items(), key=lambda kv: -kv[1][0].mean())[:4]:
    print(f"{' + '.join(c)}: {100 * s.mean():.1f} {w}")
best = max(pairs, key=lambda c: pairs[c][0].mean())
single = max((k for k in one if "joint" not in k), key=lambda k: one[k].mean())
parts, base = (best, pairs[best][0]) if pairs[best][0].mean() > one[single].mean() else ((single,), one[single])
for t in captions:
    s, w = mix(*(photos[p] for p in parts), captions[t])
    d = (s - base).astype(float)
    go = d.mean() >= 0.01 and bootstrap(d, y, 2000)[0] > 0
    print(f"{' + '.join(parts)} {100 * base.mean():.1f}, with {t} {100 * s.mean():.1f} {w} adds {gain(s, base)} {'GO' if go else 'no go'}", flush=True)
top = max(text, key=lambda k: text[k].mean())
order = torch.tensor(np.random.default_rng(1).permutation(n))
s, w = mix(*(photos[p] for p in parts), captions[top][order][:, order])
print(f"control, captions of the wrong photos: adds {gain(s, base)} {w}")

print("\n5. Do captions improve the photo side? joint minus labels only")
if "SigLIP2 joint" in one and "SigLIP2 trained" in one:
    print(f"photos only: {gain(one['SigLIP2 joint'], one['SigLIP2 trained'])}")
    if "SigLIP2 two-stage" in text:
        a, b = both["SigLIP2 joint", "SigLIP2 joint"], both["SigLIP2 trained", "SigLIP2 two-stage"]
        print(f"with captions, joint minus two-stage: {gain(a, b)}")
