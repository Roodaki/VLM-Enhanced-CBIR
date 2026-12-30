"""Exploratory, designed AFTER go_check.py gave "no go" on Corel: python shared_space.py DATASET [qwen] (from the project root).

go_check.py adds photo-photo and caption-caption similarities. The two-stage captions live in the
same space as the photos, so photo and caption vectors can also be added, which brings in the
photo-caption similarities. This measures that, on the same validation images, with weights
cross-fitted in the same way. It does not replace the preset rule.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from vlm_cbir import data  # noqa: E402
from vlm_cbir.report import bootstrap  # noqa: E402

D = sys.argv[1]
C = "".join("_" + a for a in sys.argv[2:3])  # "qwen": the two-stage runs with the new captions
torch.set_num_threads(4)
items = data.load_items(D)
val = data.load_split(D, items)["val"]
y = items.labels[val]
Y, n = torch.tensor(y), len(val)
off = ~torch.eye(n, dtype=bool)
rank = torch.arange(1, n)
fold = np.random.default_rng(0).permutation(n) % 5
wrong = np.random.default_rng(1).permutation(n)
W = np.arange(0, 1.001, 0.1)


def load(name, part):
    x = torch.tensor(np.load(f"output/embeddings/{D}/{name}_seed0.npz")[part][val].astype(np.float32))
    return x / x.norm(dim=1, keepdim=True)


def sim(x):
    x = x / x.norm(dim=1, keepdim=True)
    s = x @ x.T
    return (s - s[off].mean()) / s[off].std()


def ap(s):
    s = s.clone()
    s.fill_diagonal_(-1e9)
    hit = (Y[s.argsort(1, descending=True)[:, :-1]] == Y[:, None]).float()
    return ((hit * hit.cumsum(1) / rank).sum(1) / hit.sum(1)).numpy()


def fit(options):
    """options: {weights: similarity matrix}; the weights are chosen on four folds and scored on the fifth."""
    table, out = np.stack([ap(s) for s in options.values()]), np.empty(n)
    for f in range(5):
        out[fold == f] = table[table[:, fold != f].mean(1).argmax(), fold == f]
    return out, [round(float(w), 1) for w in list(options)[table.mean(1).argmax()]]


def show(name, a, b):
    d = (a[0] - b[0]).astype(float)
    lo, hi = bootstrap(d, y, 2000)
    print(f"{name}: {100 * a[0].mean():.1f} against {100 * b[0].mean():.1f}, {100 * d.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}], weights {a[1]}", flush=True)


models = {"CLIP": "", "SigLIP2": "_siglip2", "ConvNeXt": "_convnext"}
ready = {m: t for m, t in models.items() if os.path.exists(f"output/results/v2_clean_split/{D}/twostage{t}{C}_seed0.json")}
photo = {m: load("classid" + t, "img") for m, t in ready.items()}
text = {m: load("twostage" + t + C, "txt") for m, t in ready.items()}
S = {m: sim(x) for m, x in photo.items()}
alone = {m: (ap(s), [1.0]) for m, s in S.items()}
shared = {m: {w: sim((1 - w) * photo[m] + w * text[m]) for w in W} for m in ready}

for m in ready:
    late = fit({(1 - w, w): (1 - w) * S[m] + w * sim(text[m]) for w in W})
    both = fit({(1 - w, w): shared[m][w] for w in W})
    show(f"{m}, vectors added, against photos only", both, alone[m])
    show(f"{m}, vectors added, against similarities added", both, late)
    show(f"{m}, vectors of the wrong captions, against photos only", fit({(1 - w, w): sim((1 - w) * photo[m] + w * text[m][wrong]) for w in W}), alone[m])
    if m != "ConvNeXt" and "ConvNeXt" in alone:
        show(f"{m} with captions, against ConvNeXt photos only", both, alone["ConvNeXt"])

names = list(ready)
pairs = {(a, b): fit({(1 - w, w): (1 - w) * S[a] + w * S[b] for w in W}) for i, a in enumerate(names) for b in names[i + 1:]}
if pairs:
    best = max(pairs, key=lambda p: pairs[p][0].mean())
    for a, b in (best, best[::-1]):
        full = fit({(w, v): (1 - v) * shared[a][w] + v * S[b] for w in W[:8] for v in W[:10]})
        show(f"best trained photo pair {' + '.join(best)}, with captions added to the {a} vectors", full, pairs[best])
    for m in ready:
        show(f"{m} alone with captions, against that pair", fit({(1 - w, w): shared[m][w] for w in W}), pairs[best])
