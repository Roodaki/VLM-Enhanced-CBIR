"""Compare finished runs on validation images only: python -m vlm_cbir.validate DATASET RUN BASELINE...

Queries and gallery are validation images. Every variant uses its own best text weight, chosen
on the same images, so gains are slightly optimistic for all runs alike. Test scores are not read.
"""

import sys

import numpy as np

from . import data
from .metrics import WEIGHTS, fuse, retrieve
from .report import bootstrap


def scores(dataset, name, labels, val):
    e = np.load(f"output/embeddings/{dataset}/{name}_seed0.npz")
    img, txt = (e[k][val].astype(np.float32) for k in ("img", "txt"))
    img, txt = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (img, txt))
    here, y = np.arange(len(val)), labels[val]
    ap = lambda x: retrieve(x, y, here, here, ks=(), device="cpu")["map"]
    by_weight = {w: ap(fuse(img, txt, w)) for w in WEIGHTS}
    best = max(by_weight, key=lambda w: by_weight[w].mean())
    return {"image": ap(img), "text": ap(txt), "fused": by_weight[best], "weight": best}


def main(dataset, run, *baselines):
    items = data.load_items(dataset)
    val = data.load_split(dataset, items)["val"]
    y = items.labels[val]
    out = {n: scores(dataset, n, items.labels, val) for n in (run, *baselines)}
    for n, s in out.items():
        print(f"{n}: image {100 * s['image'].mean():.2f} text {100 * s['text'].mean():.2f} fused {100 * s['fused'].mean():.2f} at {s['weight']}")
    for b in baselines:
        for v in ("image", "text", "fused"):
            d = (out[run][v] - out[b][v]).astype(float)
            lo, hi = bootstrap(d, y)
            print(f"{run} minus {b}, {v}: {100 * d.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
